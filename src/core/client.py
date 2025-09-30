import stardog
import pandas as pd
import networkx as nx
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from src.config.settings import SCHEMA_FROM_STARDOG

class StardogClient:
    def __init__(self, endpoint, database, username, password):
        self.endpoint = endpoint
        self.database = database
        self.connection_details = {
            'endpoint': endpoint,
            'username': username,
            'password': password
        }
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.docs = None
        self.no_entity = None

    def query(self, sparql_query, use_reasoning=True, named_graphs=None):
        """Execute a SPARQL query against Stardog."""
        try:
            with stardog.Connection(self.database, **self.connection_details) as conn:
                result = conn.select(
                    sparql_query,
                    reasoning=use_reasoning,
                    named_graphs=named_graphs
                )
                return result
        except Exception as e:
            print(f"Error executing SPARQL query: {e}")
            return None

    def _human_parse_results(self, results):
        """Convert SPARQL JSON results to pandas DataFrame with shortened values."""
        data = []
        head = results['head']['vars']
        for row in results['results']["bindings"]:
            values = []
            for col in head:
                values.append(row[col]['value'].split('/')[-1] if col in row else "")
            data.append(values)
        return pd.DataFrame(data, columns=head)

    def get_schema(self):
        """Extract ontology schema: Datatype + Object properties grouped by domain, and networkx graph."""
        ontology_extraction_query = f"""
        PREFIX owl: <http://www.w3.org/2002/07/owl#>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

        SELECT ?domain ?property ?range
        FROM {SCHEMA_FROM_STARDOG}
        WHERE {{
          {{
            ?property rdf:type owl:ObjectProperty .
            OPTIONAL {{ ?property rdfs:domain ?domain . }}
            OPTIONAL {{ ?property rdfs:range ?range . }}
          }}
          UNION
          {{
            ?property rdf:type owl:DatatypeProperty .
            OPTIONAL {{ ?property rdfs:domain ?domain . }}
            OPTIONAL {{ ?property rdfs:range ?range . }}
          }}
        }}
        """

        results = self.query(ontology_extraction_query, use_reasoning=False, named_graphs=[SCHEMA_FROM_STARDOG])
        if not results:
            return None

        df = self._human_parse_results(results)

        # Datatype property view (v_schema)
        dt_props = df[df['range'].str.contains("XMLSchema", na=False)].sort_values(by='domain')
        v_schema = {}
        for _, row in dt_props.iterrows():
            domain = row['domain']
            if domain and domain not in v_schema:
                sch_prop = dt_props[dt_props['domain'] == domain]
                prop_range_dict = dict(zip(sch_prop['property'], sch_prop['range'].str.split('#').str[1]))
                v_schema[domain] = prop_range_dict

        # Full schema (Datatype + Object properties)
        schema = {}
        for _, row in df.iterrows():
            domain = row['domain']
            if not domain:
                continue
            if domain not in schema:
                domain_props = df[df['domain'] == domain]
                data_prop = domain_props[domain_props['range'].str.contains("XMLSchema", na=False)]
                obj_prop = domain_props[~domain_props['range'].str.contains("XMLSchema", na=False)]

                schema[domain] = {
                    'DatatypeProperty': dict(zip(data_prop['property'], data_prop['range'].str.split('#').str[1])),
                    'ObjectProperty': dict(zip(obj_prop['property'], obj_prop['range']))
                }

        # Create networkx graph
        G = nx.DiGraph()
        entity_relation = df[~df['range'].str.contains("XMLSchema", na=False)]
        for row in entity_relation.itertuples():
            if row.domain and row.range:  # Ensure domain and range exist
                G.add_edge(row.domain, row.range, name=row.property)

        return {
            "v_schema": v_schema,
            "schema": schema,
            "graph": G
        }

    def _embedding_formation(self, v_schema):
        """Create embeddings for schema entities using SentenceTransformer."""
        docs = []
        class_names = []
        for cls, props in v_schema.items():
            text = f"{cls}. Properties: " + ", ".join([f"{k} ({v})" for k, v in props.items()])
            docs.append(text)
            class_names.append(cls)
        embeddings = self.model.encode(docs, convert_to_numpy=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        return index, docs, len(docs)

    def _select_relevant_neighbors(self, distances, indices):
        """Automatically select relevant neighbors based on distance threshold or gap detection."""
        distances = np.array(distances)
        indices = np.array(indices)
        gaps = np.diff(distances)
        if len(gaps) == 0:
            return indices.tolist()
        largest_gap_idx = np.argmax(gaps)
        cutoff_pos = largest_gap_idx + 1
        selected_indices = indices[:cutoff_pos].tolist()
        return selected_indices

    def _main_entities(self, query, entity_count):
        """Identify main and linking entities based on query."""
        schema_info = self.get_schema()
        if not schema_info:
            return None

        if not self.index or not self.docs or not self.no_entity:
            self.index, self.docs, self.no_entity = self._embedding_formation(schema_info['v_schema'])

        q_emb = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(q_emb, k=entity_count)

        # Select relevant neighbors
        selected_indices = self._select_relevant_neighbors(D[0], I[0])
        terminals = [self.docs[idx].split('.')[0] for idx in selected_indices]
        G_undirected = schema_info['graph'].to_undirected()
        
        # Use networkx steiner_tree, or fall back to terminals if not enough nodes
        try:
            steiner_subgraph = nx.algorithms.approximation.steinertree.steiner_tree(G_undirected, terminals)
            linking_nodes = set(steiner_subgraph.nodes) - set(terminals)
        except:
            linking_nodes = set()

        return set(terminals), linking_nodes

    def _get_actual_schema(self, entity_set, schema):
        """Format schema for specified entities."""
        main_entities, linking_entities = entity_set
        sch_string = ""
        for entity in main_entities:
            if entity in schema:
                sch_string += f"Entity: [{entity}] DatatypeProperty: [{schema[entity]['DatatypeProperty']}] ObjectProperty: [{schema[entity]['ObjectProperty']}]\n"
        for entity in linking_entities:
            if entity in schema:
                sch_string += f"Entity: [{entity}] ObjectProperty: [{schema[entity]['ObjectProperty']}]\n"
        return sch_string

    def get_formatted_schema(self, query=None, entity_count=5):
        """Return schema as a formatted string for downstream use."""
        schema_info = self.get_schema()
        if not schema_info:
            return None

        schema = schema_info["schema"]
        if not query:
            # Return full schema as dict string if no query provided
            return str(schema)

        # Get relevant entities based on query
        entity_set = self._main_entities(query, entity_count)
        if not entity_set:
            return str(schema)

        # Return formatted schema for relevant entities
        return self._get_actual_schema(entity_set, schema)
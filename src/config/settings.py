import os
from dotenv import load_dotenv

load_dotenv()

# Stardog configuration
STARDOG_ENDPOINT = os.getenv("STARDOG_ENDPOINT")
STARDOG_DATABASE = os.getenv("STARDOG_DATABASE")
STARDOG_USERNAME = os.getenv("STARDOG_USERNAME")
STARDOG_PASSWORD = os.getenv("STARDOG_PASSWORD")

# Ontology prefixes for pharma sales

PREFIXES = """
PREFIX owl: <http://www.w3.org/2002/07/owl#> 
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> 
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> 
PREFIX so: <https://schema.org/> 
PREFIX stardog: <tag:stardog:api:> 
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> 
PREFIX : <http://api.stardog.com/> 
PREFIX pharma_sale_ont: <https://www.pharma.ont/>
PREFIX pharma_sale_data: <https://www.pharma.data/>
"""

SCHEMA_FROM_STARDOG = "<https://www.pharma.ont>" 
EXECUTE_FROM_STARDOG = "<https://www.pharma.data>"

# OpenAI configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

# Google configuration
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# GOOGLE_MODEL = os.getenv("GOOGLE_MODEL")

# Default LLM provider to use
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "openai")
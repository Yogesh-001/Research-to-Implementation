"""
Node 2: Software Architect Agent.
Combines research specs and RAG patterns from ChromaDB to produce a structured JSON implementation blueprint.
"""

import json
from typing import Dict, Any, List
from config import get_openai_client, get_model_name
from pipeline.knowledge_base import KnowledgeBase
from pipeline.api_transport import request_chat_completion
from pipeline.contracts import StageError, json_object, require_specs, require_blueprint, request_error
from pipeline.source_contract import bind_research_contract

class SoftwareArchitectAgent:
    """Architect that designs class structures, constructor/forward signatures, and shape flows."""

    def __init__(self):
        self.client = get_openai_client()
        self.model = get_model_name()
        self.kb = KnowledgeBase()

    def design_blueprint(self, specs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Query ChromaDB for relevant PyTorch code patterns, and combine with specs
        to output a clean code blueprint.
        """
        require_specs(specs)
        if not specs.get("facts"):
            raise StageError("Software Architect", "source-grounded facts required")
        # Formulate query string from specs
        query_text = f"{specs.get('model_name', '')} {specs.get('summary', '')}"
        for comp in specs.get("architectural_components", [])[:2]:
            query_text += f" {comp.get('name', '')} {comp.get('description', '')}"

        # Fetch matching RAG patterns
        patterns = []
        try:
            self.kb.initialize() # Ensure seeded
            patterns = self.kb.query(query_text, n_results=3)
        except Exception as exc:
            raise request_error("Software Architect retrieval", exc) from None
        if not patterns:
            raise StageError("Software Architect retrieval", "no reference patterns returned")

        patterns_str = ""
        for i, r in enumerate(patterns):
            patterns_str += f"Pattern {i+1} [{r['id']} - {r['metadata'].get('category', 'general')}]:\n{r['content']}\n\n"

        system_prompt = (
            "You are an expert PyTorch Software Architect.\n"
            "Your job is to take a research paper's architectural specifications and reference engineering patterns, "
            "and design a detailed implementation blueprint for a runnable PyTorch candidate. Preserve every source-grounded fact over retrieved patterns; identify assumptions explicitly. Do not alter rounding rules or formulas. Reference examples provide coding patterns, not research evidence. Distinguish theoretical property assumptions from valid input constraints; rely on framework autodiff for gradients unless the research requires a custom backward implementation.\n\n"
            "You must output ONLY a JSON object containing:\n"
            "{\n"
            "  \"model_name\": \"Name of the model\",\n"
            "  \"required_imports\": [\"list of import statements (e.g., 'import torch', 'import torch.nn as nn')\"],\n"
            "  \"classes\": [\n"
            "     {\n"
            "       \"name\": \"ClassName\",\n"
            "       \"inherits_from\": \"torch.nn.Module\",\n"
            "       \"constructor_signature\": \"__init__(self, ...)\",\n"
            "       \"constructor_details\": \"Explanation of submodules initialized and weights assigned\",\n"
            "       \"forward_signature\": \"forward(self, x, ...)\",\n"
            "       \"forward_logic\": \"Step-by-step description of computation and tensor transformations\",\n"
            "       \"tensor_shapes\": [\"step 1: input shape\", \"step 2: output shape\"]\n"
            "     }\n"
            "  ],\n"
            "  \"fact_coverage\": {\"F1\": {\"classes\": [\"ClassName\"], \"implementation\": \"Exact implementation mapping\"}},\n"
            "  \"validation_test_harness\": {\n"
            "     \"description\": \"How to test the model (e.g., create random tensor and run forward)\",\n"
            "     \"dummy_input_setup\": \"Python code setting up the input tensor\",\n"
            "     \"expected_output_shape\": \"Expected shape of output tensor\"\n"
            "  }\n"
            "}"
        )

        user_content = (
            f"Here are the research paper specifications:\n"
            f"{json.dumps(specs, indent=2)}\n\n"
            f"Here are the reference PyTorch patterns retrieved from our local knowledge base:\n"
            f"{patterns_str}\n"
            f"Synthesize this information into a precise blueprint. Make sure signatures are complete and cover all submodules. fact_coverage must have exactly one entry per fact ID, mapped to existing classes."
        )

        try:
            response = request_chat_completion(self.client, "Software Architect",
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            raw_content = response.choices[0].message.content
        except Exception as exc:
            raise request_error("Software Architect", exc) from None
        return bind_research_contract(json_object(raw_content, "Software Architect"), specs)


"""
Node 1: Research Analyst Agent.
Ingests paper text and page images (via vision) and extracts structured JSON architectural specifications.
"""

import json
from typing import List, Dict, Any
from config import get_openai_client, get_model_name

class ResearchAnalystAgent:
    """Vision-powered researcher that translates research papers into structured specifications."""

    def __init__(self):
        self.client = get_openai_client()
        self.model = get_model_name()

    def analyze_paper(self, text: str, page_images: List[str] | None = None) -> Dict[str, Any]:
        """
        Analyze paper text and visual page images to extract architectural specifications.
        """
        system_prompt = (
            "You are an expert Machine Learning Research Analyst. "
            "Your job is to read and analyze AI research papers (including text and mathematical equations in diagrams) "
            "and extract a complete, structured specification of the neural network architecture.\n\n"
            "You must respond ONLY with a JSON object containing:\n"
            "{\n"
            "  \"model_name\": \"Name of the model/architecture\",\n"
            "  \"summary\": \"Brief overview of what the model does and its core innovation\",\n"
            "  \"mathematical_formulations\": [\n"
            "     {\"description\": \"equation description\", \"math_notation\": \"LaTeX or plain text math\"}\n"
            "  ],\n"
            "  \"architectural_components\": [\n"
            "     {\"name\": \"component name\", \"description\": \"what it does\", \"submodules\": []}\n"
            "  ],\n"
            "  \"dimension_flow\": \"Description of tensor shape transformations from input to output\",\n"
            "  \"hyperparameters\": {\n"
            "     \"dimension\": \"default embedding size/hidden dim\",\n"
            "     \"normalization_epsilon\": \"epsilon value for layer norms\",\n"
            "     \"dropout\": \"dropout rate\",\n"
            "     \"additional_parameters\": {}\n"
            "  }\n"
            "}"
        )

        user_content = []
        user_content.append({
            "type": "text",
            "text": f"Here is the text extracted from the research paper:\n\n{text[:10000]}"
        })

        if page_images:
            for i, img_b64 in enumerate(page_images[:3]):
                user_content.append({
                    "type": "text",
                    "text": f"Below is the rendered image of Page {i + 1} from the paper. Use it to verify layer sizes, math equations, or structural diagrams."
                })
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}"
                    }
                })

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            raw_content = response.choices[0].message.content
            return json.loads(raw_content)
        except Exception as e:
            # Fallback simple dictionary in case of network or schema error
            return {
                "model_name": "Extracted Model",
                "summary": f"Failed to extract fully: {e}",
                "mathematical_formulations": [],
                "architectural_components": [],
                "dimension_flow": "Unknown",
                "hyperparameters": {}
            }
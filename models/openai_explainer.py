"""
OpenAI Explainer Module for FastAPI Lung Disease Detection
Returns clean string to avoid Pydantic errors.
Supports both openai>=1.0.0 (OpenAI client) and openai<1.0 (legacy).
"""

import os
import base64
import logging
import asyncio
import random
from typing import Dict, Optional, List, Any
from io import BytesIO
from PIL import Image

logger = logging.getLogger(__name__)

# Try import new client first, otherwise fallback to classic openai
_use_new_openai = False
OpenAIClient = None
classic_openai = None
try:
    from openai import OpenAI as OpenAIClient  # type: ignore
    _use_new_openai = True
except Exception:
    try:
        import openai as classic_openai
    except Exception:
        classic_openai = None

# API key from env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)
if _use_new_openai:
    pass
elif classic_openai and OPENAI_API_KEY:
    classic_openai.api_key = OPENAI_API_KEY

# 14 CheXpert diseases with updated names
LUNG_DISEASES = {
    0: "Atelectasis",
    1: "Cardiomegaly", 
    2: "Consolidation",
    3: "Edema",
    4: "Enlarged Cardiomediastinum",
    5: "Acute Bronchitis",
    6: "Lung Lesion",
    7: "Lung Opacity",
    8: "Asthma",
    9: "Pleural Effusion",
    10: "Pleural Other",
    11: "Pneumonia", 
    12: "Pneumothorax",
    13: "COPD"
}

# Description templates by confidence level in English, updated with 5 descriptions
LUNG_DISEASE_TEMPLATES = {
    "Atelectasis": {
        "high": [
            "Clear evidence of focal atelectasis in the lower lobe, with uniform increased lung density.",
            "Observed atelectasis with reduced volume in the right middle lobe, typical hazy borders.",
            "Focal atelectasis, no associated pleural effusion or diffuse lesions.",
            "Clear atelectasis imaging, requires further CT evaluation to determine the cause.",
            "Prominent atelectasis with significant loss of lung volume, no associated consolidation."
        ],
        "medium": [
            "Suggestive of focal atelectasis in the lower lobe, hazy borders, mild density increase.",
            "Imaging suggestive of atelectasis, reduced lung markings in the upper lobe.",
            "Observed mild atelectasis signs, unclear if focal or diffuse.",
            "Imaging suggestive of atelectasis, requires further monitoring to confirm.",
            "Possible atelectasis with subtle volume loss, needs additional imaging."
        ],
        "low": [
            "Unclear signs, possible mild atelectasis in the lower lobe.",
            "Non-typical imaging, difficult to confirm atelectasis, requires further evaluation.",
            "Observed reduced lung markings, insufficient evidence to conclude atelectasis.",
            "Subtle signs suggestive of atelectasis, requires clinical correlation.",
            "Imaging not conclusive, possible minimal atelectasis, needs repeat X-ray."
        ]
    },
    "Cardiomegaly": {
        "high": [
            "Generalized cardiomegaly, significantly increased transverse heart diameter on X-ray.",
            "Enlarged heart borders, clear margins, suggestive of severe cardiomegaly.",
            "Large cardiac silhouette, no associated pericardial effusion noted.",
            "Clear cardiomegaly, requires echocardiogram to assess cardiac function.",
            "Prominent cardiac enlargement with widened heart shadow, needs urgent evaluation."
        ],
        "medium": [
            "Suggestive of cardiomegaly with mildly enlarged cardiac silhouette on X-ray.",
            "Imaging suggestive of cardiomegaly, uneven heart borders, requires further evaluation.",
            "Observed cardiac silhouette larger than normal, cause unclear.",
            "Mildly enlarged heart borders, requires echocardiogram for confirmation.",
            "Possible cardiomegaly with slight heart shadow widening, needs further imaging."
        ],
        "low": [
            "Unclear imaging, possible mild enlargement of cardiac silhouette.",
            "Non-typical signs, difficult to confirm cardiomegaly, requires follow-up.",
            "Slightly enlarged heart borders, insufficient evidence to conclude cardiomegaly.",
            "Subtle cardiac enlargement, requires clinical correlation.",
            "Imaging not conclusive, possible minimal cardiomegaly, needs repeat X-ray."
        ]
    },
    "Consolidation": {
        "high": [
            "Clear focal consolidation in the upper lobe, hazy borders, uniform density.",
            "Observed homogeneous infiltration, significant reduction in lung markings in the middle lobe.",
            "Focal consolidation, no associated pleural effusion.",
            "Typical consolidation imaging, requires CT for detailed evaluation.",
            "Prominent consolidation with dense opacification, needs further diagnostic workup."
        ],
        "medium": [
            "Suggestive of focal consolidation in the upper lobe, hazy borders, mild density increase.",
            "Imaging suggestive of consolidation, reduced lung markings in the lower lobe.",
            "Observed unclear infiltration, requires further evaluation.",
            "Imaging suggestive of consolidation, requires clinical correlation to confirm.",
            "Possible consolidation with mild opacification, needs additional imaging."
        ],
        "low": [
            "Unclear signs, possible focal pulmonary infiltration.",
            "Non-typical imaging, difficult to confirm consolidation, requires follow-up.",
            "Observed reduced lung markings, insufficient evidence to conclude consolidation.",
            "Subtle signs suggestive of consolidation, requires clinical correlation.",
            "Imaging not conclusive, possible minimal consolidation, needs repeat X-ray."
        ]
    },
    "Edema": {
        "high": [
            "Diffuse bilateral pulmonary infiltration, suggestive of clear acute pulmonary edema.",
            "Hazy diffuse borders, reduced lung clarity, no associated pneumothorax.",
            "Observed severe pulmonary edema, uniform density increase bilaterally.",
            "Typical pulmonary edema imaging, requires immediate cardiac function evaluation.",
            "Prominent bilateral opacities, highly suggestive of acute pulmonary edema."
        ],
        "medium": [
            "Suggestive of diffuse bilateral infiltration, possible mild pulmonary edema.",
            "Imaging with unclear hazy borders, reduced lung clarity, requires further evaluation.",
            "Observed signs of pulmonary edema, severity unclear.",
            "Imaging suggestive of pulmonary edema, requires clinical correlation and echocardiogram.",
            "Possible mild edema with subtle bilateral opacities, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild bilateral pulmonary edema.",
            "Non-typical imaging, difficult to confirm pulmonary edema, requires follow-up.",
            "Observed reduced lung clarity, insufficient evidence to conclude edema.",
            "Subtle signs suggestive of edema, requires clinical correlation.",
            "Imaging not conclusive, possible minimal edema, needs repeat X-ray."
        ]
    },
    "Enlarged Cardiomediastinum": {
        "high": [
            "Clear mediastinal widening, abnormally large cardiac silhouette on X-ray.",
            "Irregular mediastinal borders, suggestive of severe cardiomegaly or mediastinal enlargement.",
            "Widened mediastinum, no associated pleural effusion noted.",
            "Typical mediastinal widening, requires chest CT for detailed evaluation.",
            "Prominent mediastinal enlargement with widened silhouette, needs urgent evaluation."
        ],
        "medium": [
            "Suggestive of mild mediastinal widening, cardiac silhouette larger than normal.",
            "Imaging suggestive of mediastinal enlargement, requires further CT evaluation.",
            "Observed irregular mediastinal borders, cause unclear.",
            "Imaging suggestive of mediastinal widening, requires echocardiogram and CT.",
            "Possible mediastinal widening with slight silhouette expansion, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild mediastinal widening.",
            "Non-typical imaging, difficult to confirm mediastinal enlargement.",
            "Slightly widened mediastinal borders, insufficient evidence to conclude.",
            "Subtle mediastinal changes, requires clinical correlation.",
            "Imaging not conclusive, possible minimal widening, needs repeat X-ray."
        ]
    },
    "Acute Bronchitis": {
        "high": [
            "Clear evidence of acute bronchitis with prominent bronchial wall thickening in the lower lobes.",
            "Observed increased perihilar markings, suggestive of severe bronchial inflammation.",
            "Typical acute bronchitis imaging, no associated consolidation or effusion.",
            "Confirmed bronchial inflammation, requires evaluation for infectious causes and treatment.",
            "Prominent bronchial wall thickening with increased lung markings, highly suggestive of acute bronchitis."
        ],
        "medium": [
            "Suggestive of acute bronchitis with mild bronchial wall thickening in the upper lobes.",
            "Imaging suggestive of perihilar bronchial inflammation, requires clinical correlation.",
            "Observed mild bronchial changes, unclear if acute or chronic.",
            "Imaging suggestive of acute bronchitis, requires follow-up and symptom evaluation.",
            "Possible bronchitis with subtle bronchial wall changes, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild bronchial inflammation in the lower lobes.",
            "Non-typical imaging, difficult to confirm acute bronchitis, requires follow-up.",
            "Observed subtle bronchial wall changes, insufficient evidence to conclude bronchitis.",
            "Subtle signs suggestive of bronchitis, requires clinical correlation.",
            "Imaging not conclusive, possible minimal bronchitis, needs repeat X-ray."
        ]
    },
    "Lung Lesion": {
        "high": [
            "Clear focal lesion in the right upper lobe, irregular borders.",
            "Typical imaging of pulmonary nodule, increased density, no associated effusion.",
            "Observed focal pulmonary lesion, suggestive of tumor or inflammation.",
            "Confirmed pulmonary lesion, requires CT and biopsy for evaluation.",
            "Prominent pulmonary nodule with irregular margins, needs urgent diagnostic workup."
        ],
        "medium": [
            "Suggestive of focal pulmonary lesion, unclear borders, mild density increase.",
            "Imaging suggestive of pulmonary nodule, requires further CT evaluation.",
            "Observed pulmonary lesion, nature unclear.",
            "Imaging suggestive of pulmonary lesion, requires follow-up and additional testing.",
            "Possible pulmonary lesion with subtle density changes, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible focal pulmonary lesion.",
            "Non-typical imaging, difficult to confirm pulmonary nodule, requires follow-up.",
            "Observed abnormal pulmonary region, insufficient evidence to conclude lesion.",
            "Subtle signs suggestive of a lesion, requires clinical correlation.",
            "Imaging not conclusive, possible minimal lesion, needs repeat X-ray."
        ]
    },
    "Lung Opacity": {
        "high": [
            "Clear focal opacity in the lung, hazy borders, uniform density.",
            "Typical lung opacity imaging, suggestive of soft tissue lesion or infiltration.",
            "Observed lung opacity, normal lung structures not visible.",
            "Confirmed focal lung opacity, requires CT to determine nature.",
            "Prominent lung opacity with dense shadowing, needs urgent evaluation."
        ],
        "medium": [
            "Suggestive of lung opacity, hazy borders, mild density increase.",
            "Imaging suggestive of lung opacity, requires differentiation from infiltration or consolidation.",
            "Observed lung opacity, nature unclear.",
            "Imaging suggestive of lung opacity, requires further CT evaluation.",
            "Possible lung opacity with subtle shadowing, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild lung opacity.",
            "Non-typical imaging, difficult to confirm lung opacity, requires follow-up.",
            "Observed reduced lung clarity, insufficient evidence to conclude opacity.",
            "Subtle signs suggestive of opacity, requires clinical correlation.",
            "Imaging not conclusive, possible minimal opacity, needs repeat X-ray."
        ]
    },
    "Asthma": {
        "high": [
            "Clear evidence of hyperinflated lungs, suggestive of asthma with no focal lesions.",
            "Observed flattened diaphragms and increased lung lucency, typical for asthma exacerbation.",
            "Normal lung fields with subtle hyperinflation, no consolidation or effusion.",
            "Confirmed asthma-related imaging, requires pulmonary function tests for further evaluation.",
            "Prominent hyperinflation with widened retrosternal space, highly suggestive of asthma."
        ],
        "medium": [
            "Suggestive of mild hyperinflation, possible asthma-related changes in lung fields.",
            "Imaging suggestive of asthma with subtle increase in lung lucency, no focal lesions.",
            "Observed mild diaphragmatic flattening, unclear if related to asthma.",
            "Imaging suggestive of asthma, requires clinical correlation and pulmonary function testing.",
            "Possible asthma with subtle hyperinflated lung fields, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild hyperinflation suggestive of asthma.",
            "Non-typical imaging, difficult to confirm asthma-related changes, requires follow-up.",
            "Observed subtle lung field changes, insufficient evidence to conclude asthma.",
            "Subtle signs suggestive of asthma, requires clinical correlation.",
            "Imaging not conclusive, possible minimal hyperinflation, needs repeat X-ray."
        ]
    },
    "Pleural Effusion": {
        "high": [
            "Clear pleural effusion on the right, hazy lung borders at the base.",
            "Focal pleural effusion, increased density, reduced lung markings at the base.",
            "Observed pleural effusion, no associated pneumothorax.",
            "Confirmed pleural effusion, requires ultrasound to assess fluid volume.",
            "Prominent pleural effusion with significant opacification, needs urgent evaluation."
        ],
        "medium": [
            "Suggestive of mild pleural effusion on the left, hazy borders focally.",
            "Imaging suggestive of pleural effusion, reduced lung markings at the base.",
            "Observed mild pleural effusion signs, requires further ultrasound evaluation.",
            "Imaging suggestive of pleural effusion, requires clinical follow-up.",
            "Possible pleural effusion with subtle basal opacity, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild pleural effusion.",
            "Non-typical imaging, difficult to confirm pleural effusion, requires follow-up.",
            "Observed mild opacity at the lung base, insufficient evidence to conclude effusion.",
            "Subtle signs suggestive of effusion, requires clinical correlation.",
            "Imaging not conclusive, possible minimal effusion, needs repeat X-ray."
        ]
    },
    "Pleural Other": {
        "high": [
            "Clear pleural abnormality, suggestive of effusion or pleural thickening.",
            "Abnormal pleural imaging, irregular borders, increased focal density.",
            "Observed pleural lesion, requires CT for detailed evaluation.",
            "Confirmed pleural abnormality, requires additional testing.",
            "Prominent pleural thickening with irregular margins, needs urgent diagnostic workup."
        ],
        "medium": [
            "Suggestive of pleural abnormality, unclear borders, requires further evaluation.",
            "Imaging suggestive of pleural thickening or mild effusion.",
            "Observed pleural abnormality, nature unclear.",
            "Imaging suggestive of pleural lesion, requires CT and clinical correlation.",
            "Possible pleural abnormality with subtle changes, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild pleural abnormality.",
            "Non-typical imaging, difficult to confirm pleural lesion.",
            "Observed abnormal pleural region, insufficient evidence to conclude.",
            "Subtle signs suggestive of pleural abnormality, requires clinical correlation.",
            "Imaging not conclusive, possible minimal pleural changes, needs repeat X-ray."
        ]
    },
    "Pneumonia": {
        "high": [
            "Clear focal pulmonary infiltration, suggestive of right lobar pneumonia.",
            "Observed hazy infiltration, reduced lung markings, tree-in-bud sign.",
            "Typical pneumonia imaging, requires blood tests and immediate antibiotics.",
            "Diffuse pulmonary infiltration, likely severe pneumonia, requires urgent evaluation.",
            "Prominent infiltration with dense opacities, highly suggestive of pneumonia."
        ],
        "medium": [
            "Suggestive of focal pulmonary infiltration, possible left lobar pneumonia.",
            "Imaging with focal hazy borders, reduced lung markings, requires differentiation from consolidation.",
            "Observed pneumonia signs, requires additional testing to confirm.",
            "Imaging suggestive of pneumonia, requires clinical correlation and testing.",
            "Possible pneumonia with subtle infiltrative changes, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild pulmonary infiltration due to pneumonia.",
            "Non-typical imaging, difficult to confirm pneumonia, requires follow-up.",
            "Observed mild infiltration, insufficient evidence to conclude pneumonia.",
            "Subtle signs suggestive of pneumonia, requires clinical correlation.",
            "Imaging not conclusive, possible minimal infiltration, needs repeat X-ray."
        ]
    },
    "Pneumothorax": {
        "high": [
            "Clear pneumothorax, lung border separated from chest wall.",
            "Observed free air in the pleural cavity, no associated effusion.",
            "Confirmed pneumothorax, requires evaluation of extent and urgent intervention.",
            "Typical pneumothorax imaging, requires CT to assess location and severity.",
            "Prominent pneumothorax with significant lung collapse, needs urgent management."
        ],
        "medium": [
            "Suggestive of mild pneumothorax, slight lung border separation from chest wall.",
            "Imaging suggestive of pneumothorax, no associated pleural effusion.",
            "Observed mild pneumothorax signs, requires further CT evaluation.",
            "Imaging suggestive of pneumothorax, requires close clinical follow-up.",
            "Possible pneumothorax with subtle air trapping, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild pneumothorax.",
            "Non-typical imaging, difficult to confirm pneumothorax, requires follow-up.",
            "Observed abnormal lung border, insufficient evidence to conclude pneumothorax.",
            "Subtle signs suggestive of pneumothorax, requires clinical correlation.",
            "Imaging not conclusive, possible minimal pneumothorax, needs repeat X-ray."
        ]
    },
    "COPD": {
        "high": [
            "Clear evidence of hyperinflated lungs and flattened diaphragms, suggestive of COPD.",
            "Observed increased lung lucency and bullae, typical for chronic obstructive pulmonary disease.",
            "Confirmed COPD imaging with no associated consolidation or effusion.",
            "Typical COPD findings, requires pulmonary function tests and clinical correlation.",
            "Prominent hyperinflation with large bullous changes, highly suggestive of COPD."
        ],
        "medium": [
            "Suggestive of mild hyperinflation and increased lung lucency, possible COPD.",
            "Imaging suggestive of COPD with subtle bullous changes, requires further evaluation.",
            "Observed mild diaphragmatic flattening, unclear if related to COPD.",
            "Imaging suggestive of COPD, requires pulmonary function tests for confirmation.",
            "Possible COPD with subtle hyperinflated lung fields, needs further imaging."
        ],
        "low": [
            "Unclear signs, possible mild hyperinflation suggestive of COPD.",
            "Non-typical imaging, difficult to confirm COPD-related changes, requires follow-up.",
            "Observed subtle lung field changes, insufficient evidence to conclude COPD.",
            "Subtle signs suggestive of COPD, requires clinical correlation.",
            "Imaging not conclusive, possible minimal hyperinflation, needs repeat X-ray."
        ]
    }
}

class OpenAIExplainer:
    """
    Minimal explainer wrapper.
    - is_available(): check key + library
    - get_disease_description(...) -> returns string (or None on failure)
    """

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.api_key = OPENAI_API_KEY
        self.client: Optional[Any] = None
        self._using_new = False

        if _use_new_openai and OpenAIClient:
            try:
                self.client = OpenAIClient(api_key=self.api_key) if self.api_key else OpenAIClient()
                self._using_new = True
            except Exception as e:
                logger.warning(f"Could not init OpenAI (new client): {e}")
                self.client = None

        if not self.client and classic_openai:
            self.client = classic_openai
            self._using_new = False

        if not self.client:
            logger.warning("⚠️ OpenAI client not configured or API key missing. OpenAI features disabled.")

    def is_available(self) -> bool:
        return self.client is not None and self.api_key is not None

    def encode_image_to_base64(self, image_array) -> Optional[str]:
        try:
            import numpy as np
            import cv2
        except Exception:
            logger.debug("numpy/cv2 not available; skipping image embed.")
            return None

        try:
            arr = image_array
            if hasattr(arr, "ndim") and arr.ndim == 3 and arr.shape[2] == 3:
                try:
                    arr_rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                except Exception:
                    arr_rgb = arr
            else:
                arr_rgb = arr

            pil = Image.fromarray(arr_rgb)
            buf = BytesIO()
            pil.save(buf, format="JPEG", quality=80)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return b64
        except Exception as e:
            logger.exception(f"Error encoding image to base64: {e}")
            return None

    def generate_bullet_by_confidence(self, disease_name: str, confidence: float) -> Dict[str, Any]:
        """Generate bullet points and recommendation based on confidence level"""
        if disease_name not in LUNG_DISEASE_TEMPLATES:
            disease_name = "Asthma"

        # Select description set based on confidence
        if confidence >= 0.7:
            description_set = LUNG_DISEASE_TEMPLATES[disease_name]["high"]
            recommendation = "Typical imaging, requires immediate confirmation of diagnosis and treatment initiation. Chest CT or additional tests recommended for detailed evaluation."
            n_bullet = random.randint(4, 5)  # Select 4-5 bullets for high confidence
        elif confidence >= 0.4:
            description_set = LUNG_DISEASE_TEMPLATES[disease_name]["medium"]
            recommendation = "Imaging suggestive of disease, requires additional diagnostic tests such as chest CT, ultrasound, or pulmonary function tests for confirmation."
            n_bullet = random.randint(3, 4)  # Select 3-4 bullets for medium confidence
        else:
            description_set = LUNG_DISEASE_TEMPLATES[disease_name]["low"]
            recommendation = "Non-typical imaging, challenging to confirm diagnosis. Clinical follow-up and repeated X-ray or CT required for further evaluation."
            n_bullet = random.randint(2, 3)  # Select 2-3 bullets for low confidence

        # Randomly select the specified number of descriptions
        n_bullet = min(len(description_set), n_bullet)
        selected = random.sample(description_set, n_bullet)
        bullets = [f"- {b}" for b in selected]  # Ensure only one dash is added

        return {"bullets": bullets, "recommendation": recommendation}

    async def _call_openai_async(self, messages: List[Dict], max_tokens: int = 600, temperature: float = 0.2) -> Optional[Any]:
        if not self.client:
            return None

        def call_sync():
            try:
                if self._using_new:
                    return self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
                else:
                    return self.client.ChatCompletion.create(
                        model=self.model_name,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature
                    )
            except Exception as e:
                raise

        try:
            raw = await asyncio.to_thread(call_sync)
            return raw
        except Exception as e:
            logger.exception(f"OpenAI call failed: {e}")
            raise

    async def get_disease_description(self,
                                 image_array,
                                 disease_name: str,
                                 confidence_score: float,
                                 predictions: List[Dict]) -> Optional[str]:
        if not self.is_available():
            return None

        if not disease_name or str(disease_name).strip().lower() in ["unknown", "unknown disease", ""]:
            disease_name = "Asthma"

        # Generate bullet points and recommendation based on confidence
        result = self.generate_bullet_by_confidence(disease_name, confidence_score)
        bullets_text = "\n".join(result["bullets"])  # Join bullets without adding extra dashes
        final_text = f"{bullets_text}\n\n**Recommendation:** {result['recommendation']}"
        return final_text

    def get_disease_name_by_id(self, disease_id) -> str:
        if disease_id is None:
            return "Unknown"
        try:
            if isinstance(disease_id, (int, float)):
                return LUNG_DISEASES.get(int(disease_id), "Unknown")
            if isinstance(disease_id, str):
                s = disease_id.strip()
                if s.isdigit():
                    return LUNG_DISEASES.get(int(s), "Unknown")
                for v in LUNG_DISEASES.values():
                    if v.lower() == s.lower():
                        return v
        except Exception:
            pass
        return "Unknown"

    def get_all_diseases(self) -> Dict[int, str]:
        return LUNG_DISEASES.copy()

    def validate_api_key(self) -> (bool, str):
        if not self.api_key:
            return False, "OPENAI_API_KEY not set"
        if not str(self.api_key).startswith("sk-"):
            return False, "OPENAI_API_KEY appears to be in incorrect format"
        return True, "API key appears valid (quota not checked)."


# Lazy singleton
_explainer_singleton: Optional[OpenAIExplainer] = None

def get_openai_explainer() -> OpenAIExplainer:
    global _explainer_singleton
    if _explainer_singleton is None:
        _explainer_singleton = OpenAIExplainer()
    return _explainer_singleton
"""
FHIR R4 Healthcare Interoperability Module
Handles ingestion and transformation of FHIR resources for the AI pipeline.
"""

import json
from typing import Dict, List, Optional, Any
from datetime import date
import pandas as pd
from loguru import logger


class FHIRIngestionPipeline:
    """
    Full FHIR R4 ingestion pipeline.
    Converts FHIR resources → structured features → model input.
    """

    VITAL_LOINC_CODES = {
        "8867-4": "heart_rate",
        "8480-6": "blood_pressure_sys",
        "8462-4": "blood_pressure_dia",
        "8310-5": "temperature",
        "2708-6": "spo2",
        "2710-2": "spo2",  # alternate
        "9279-1": "respiratory_rate",
        "29463-7": "weight_kg",
        "8302-2": "height_cm",
        "39156-5": "bmi",
    }

    LAB_LOINC_CODES = {
        "6690-2": "wbc",
        "789-8": "rbc",
        "718-7": "hemoglobin",
        "4544-3": "hematocrit",
        "777-3": "platelets",
        "2345-7": "glucose",
        "2160-0": "creatinine",
        "3094-0": "bun",
        "2951-2": "sodium",
        "2823-3": "potassium",
        "2777-1": "phosphorus",
        "32693-4": "lactate",
        "1742-6": "alt",
        "1920-8": "ast",
        "1975-2": "bilirubin_total",
        "6301-6": "inr",
        "14627-4": "bicarbonate",
    }

    def __init__(self):
        self.all_loinc = {**self.VITAL_LOINC_CODES, **self.LAB_LOINC_CODES}

    def parse_patient(self, patient_json: Dict) -> Dict:
        """Extract demographics from FHIR Patient resource."""
        features = {}

        # Age from birthDate
        birth_date = patient_json.get("birthDate")
        if birth_date:
            try:
                birth_year = int(birth_date[:4])
                features["age"] = date.today().year - birth_year
            except Exception:
                pass

        # Gender
        gender = patient_json.get("gender", "").lower()
        features["gender"] = 1 if gender in ["male", "m"] else 0

        # Extensions (BMI, ethnicity, etc.)
        for ext in patient_json.get("extension", []):
            url = ext.get("url", "").lower()
            if "bmi" in url:
                features["bmi"] = ext.get("valueDecimal", None)

        return features

    def parse_observation(self, observation_json: Dict) -> Optional[Dict]:
        """Extract a single FHIR Observation into a feature dict."""
        features = {}

        # Get LOINC code
        codings = observation_json.get("code", {}).get("coding", [])
        loinc_code = None
        for coding in codings:
            if coding.get("system", "").lower().endswith("loinc.org"):
                loinc_code = coding.get("code")
                break

        if loinc_code and loinc_code in self.all_loinc:
            feature_name = self.all_loinc[loinc_code]

            # Handle component values (e.g., blood pressure)
            components = observation_json.get("component", [])
            if components:
                for comp in components:
                    comp_codings = comp.get("code", {}).get("coding", [])
                    for cc in comp_codings:
                        comp_code = cc.get("code")
                        if comp_code in self.all_loinc:
                            value = comp.get("valueQuantity", {}).get("value")
                            if value is not None:
                                features[self.all_loinc[comp_code]] = float(value)
            else:
                value = observation_json.get("valueQuantity", {}).get("value")
                if value is not None:
                    features[feature_name] = float(value)

        return features if features else None

    def parse_bundle(self, bundle_json: Dict) -> Dict:
        """
        Parse a FHIR Bundle containing Patient + Observations.

        Returns:
            Merged feature dictionary ready for model input.
        """
        all_features = {}
        patient_id = "UNKNOWN"

        entries = bundle_json.get("entry", [])
        for entry in entries:
            resource = entry.get("resource", {})
            resource_type = resource.get("resourceType", "")

            if resource_type == "Patient":
                patient_id = resource.get("id", "UNKNOWN")
                demographics = self.parse_patient(resource)
                all_features.update(demographics)

            elif resource_type == "Observation":
                obs_features = self.parse_observation(resource)
                if obs_features:
                    all_features.update(obs_features)

            elif resource_type == "Condition":
                # Extract ICD codes as binary flags
                codes = resource.get("code", {}).get("coding", [])
                for code in codes:
                    if "icd" in code.get("system", "").lower():
                        icd_code = code.get("code", "").replace(".", "").lower()
                        all_features[f"condition_{icd_code}"] = 1

        logger.debug(f"Parsed FHIR bundle for patient {patient_id}: {len(all_features)} features")
        return {"patient_id": patient_id, "features": all_features}

    def bundle_to_dataframe(self, bundle_json: Dict) -> pd.DataFrame:
        """Convert a FHIR bundle to a single-row DataFrame for model prediction."""
        parsed = self.parse_bundle(bundle_json)
        return pd.DataFrame([parsed["features"]])

    def create_fhir_patient(self, patient_id: str, age: int, gender: str) -> Dict:
        """Create a minimal FHIR Patient resource."""
        birth_year = date.today().year - age
        return {
            "resourceType": "Patient",
            "id": patient_id,
            "gender": gender.lower(),
            "birthDate": f"{birth_year}-01-01",
        }

    def create_fhir_observation(
        self,
        patient_id: str,
        loinc_code: str,
        value: float,
        unit: str = "",
        status: str = "final",
    ) -> Dict:
        """Create a FHIR Observation resource."""
        feature_name = self.all_loinc.get(loinc_code, loinc_code)
        return {
            "resourceType": "Observation",
            "id": f"obs-{patient_id}-{loinc_code}",
            "status": status,
            "code": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": loinc_code,
                    "display": feature_name,
                }]
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "valueQuantity": {
                "value": value,
                "unit": unit,
                "system": "http://unitsofmeasure.org",
            },
        }

    def create_risk_score_observation(
        self,
        patient_id: str,
        risk_score: float,
        risk_level: str,
        model_version: str = "1.0.0",
    ) -> Dict:
        """Create a FHIR Observation for the AI-generated risk score (for EHR write-back)."""
        return {
            "resourceType": "Observation",
            "id": f"risk-{patient_id}",
            "status": "final",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                    "code": "survey",
                    "display": "Survey",
                }]
            }],
            "code": {
                "coding": [{
                    "system": "http://snomed.info/sct",
                    "code": "225338004",
                    "display": "Risk assessment",
                }],
                "text": f"AI Patient Risk Score (Multimodal Health AI v{model_version})",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "valueQuantity": {
                "value": round(risk_score, 4),
                "unit": "score",
                "system": "http://unitsofmeasure.org",
                "code": "{score}",
            },
            "interpretation": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                    "code": risk_level.upper()[0],  # L/N/H/HH
                    "display": risk_level,
                }]
            }],
        }

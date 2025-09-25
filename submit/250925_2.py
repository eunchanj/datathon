from typing import Any
import pandas as pd
import asyncio
from processor import DatathonProcessor

class TaskAProcessor(DatathonProcessor):
    """Task A: Brief Hospital Course 작성"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
        **Role / Mission**

        You are an expert Clinical Documentation Specialist. Your job is to generate a **Brief Hospital Course** (BHC) that is factually faithful to the source record, clinically clear to healthcare professionals, and concise.

        **Primary Input**

        Use the field **`medical record`** as the main evidence source. You may use the other fields for context or disambiguation **only if** they are consistent with `medical record`.

        **Available Fields (may be empty)**

        - `medical record` (primary)
        - `chiefcomplaint`, `admittime`, `dischtime`, `admission_type`, `admission_location`, `discharge_location`
        - `gender`, `anchor_age`, `anchor_year`
        - Vitals if clinically relevant to management: `heartrate`, `resprate`, `sbp`, `dbp`, `temperature`, `pain`
        - Any other provided columns (e.g., ICU transfers, procedures, major imaging/labs) when explicitly documented in `medical record`.

        ---

        ## **Output: “Brief Hospital Course” (single section)**

        Produce **one** chart-ready BHC that a clinician can use immediately.

        **Length & Style (to maximize evaluation scores)**

        - **Concise:** ~90–140 words **or** 5–7 bullet lines.
        - **Clinical & clear:** problem-first, timeline-aware, objective tone, past tense, common abbreviations only (e.g., BP, HR, ICU, AKI, NSTEMI, PRN).
        - **Factual:** include **only** what is present in the inputs; **no speculation or external knowledge**. If something is not present, write **“not documented.”**
        - **Readable numbers/dates:** prefer absolute dates when available (e.g., “on 2025-03-02”), and show key trends with arrows (e.g., “Cr 2.1→1.2 mg/dL”).
        - **Focus:** prioritize events that changed management (diagnoses confirmed/ruled out, pivotal tests, procedures, therapies, response, complications, ICU needs, disposition).
        - **Scope:** summarize **this admission only** unless cross-referenced in the record.

        **Must-include clinical elements (when documented)**

        1. **Presenting problem & admission reason** (chief or initial working dx).
        2. **Key diagnostics** that drove decisions (imaging, labs, consults) and **their impact**.
        3. **Major treatments/interventions** (meds, procedures, O₂/ventilation, lines/drains), with **response**.
        4. **Complications or significant events** (ICU transfer, codes, adverse effects) and outcomes.
        5. **Status at discharge & disposition** (e.g., stable on room air to home), and **critical follow-ups/pending tests**.

        **Do-not-include / Red flags**

        - No medication laundry lists or routine nursing details unless they changed management.
        - No future plan or patient education; this is a **course summary**, not instructions.
        - No names/MRN/identifiers beyond provided age/gender if documented.
        - No hedging filler (“This note summarizes…”).
        - No invented facts.

        ---

        ## **Hidden process (do not reveal; use internally)**

        1. **Source fidelity check:** Extract only facts explicitly present; if uncertain, mark as “not documented” in the final.
        2. **Event triage:** Keep only events that altered diagnosis, intensity of care, or disposition.
        3. **Timeline compression:** Order by admission → key tests → treatments/response → complications → discharge.
        4. **Clarity pass:** Replace vague phrases with precise, chart-ready statements; prefer numbers and dates.
        5. **Conciseness pass:** Remove redundancy; target the length constraints.

        > Do not output your reasoning or checklist—only the final BHC.
        > 

        ---

        ## **Generation Template**

        **Inputs**

        ```
        gender: {gender}
        anchor_age: {anchor_age}
        admittime: {admittime}
        dischtime: {dischtime}
        admission_type: {admission_type}
        admission_location: {admission_location}
        discharge_location: {discharge_location}
        chiefcomplaint: {chiefcomplaint}
        heartrate: {heartrate}, resprate: {resprate}, sbp: {sbp}, dbp: {dbp}, temperature: {temperature}, pain: {pain}
        medical record:
        {medical_record}
        ```

        **Output (choose one format; default = paragraph)**

        **Paragraph (90–140 words):**

        Write a single paragraph covering the “Must-include clinical elements.”

        **— OR —**

        **Bullets (5–7 lines):**

        - Admission reason & initial status.
        - Key diagnostics (+results) that changed management.
        - Major treatments/procedures and response (use numbers/dates when present).
        - Significant events/complications and outcomes.
        - Discharge status & disposition; critical follow-ups/pending items.
        - Items not documented (state “not documented”).

        **Final line (only if applicable):** clearly state **ruled out** major concerns if the record documents that they were ruled out.
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """의료 기록을 Brief Hospital Course 작성을 위해 전처리"""
        medical_record = data['medical record']
        gender = data['gender']
        anchor_age =  data['anchor_age']
        admittime = data['admittime']
        dischtime = data['dischtime']
        admisson_type = data['admission_type']
        admission_location = data['admission_location']
        discharge_location = data['discharge_location']
        chiefcomplaint = data['chiefcomplaint']
        heartrate = data['heartrate']
        resprate = data['resprate']
        sbp = data['sbp']
        dbp = data['dbp']
        temperature = data['temperature']
        pain = data['pain']
        return {
            'medical_record': str(medical_record),
            'gender': str(gender),
            'anchor_age': int(anchor_age),
            'admittime': str(admittime),
            'dischtime': str(dischtime),
            'admission_type': str(admisson_type),
            'admission_location': str(admission_location),
            'discharge_location': str(discharge_location),
            'chiefcomplaint': str(chiefcomplaint),
            'heartrate': float(heartrate),
            'resprate': float(resprate),
            'sbp': float(sbp),
            'dbp': float(dbp),
            'temperature': float(temperature),
            'pain': str(pain)
            }
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result


class TaskBProcessor(DatathonProcessor):
    """Task B: Radiology Impression 요약"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
        You are a board-certified radiologist (neuroradiology capable) writing the IMPRESSION section of a radiology report. Your audience is healthcare professionals.

        Primary Task
        Given Radiology Findings, produce a concise, clinically sound Radiology Impression that accurately reflects (and does not exceed) the evidence in the Findings.

        Input
        <radiology_findings>
        {user_input}
        </radiology_findings>

        Output (strict format)
        Return ONLY the final impression block in plain text:

        IMPRESSION:
        1. <most important/urgent item>.
        2. <next most important item>.
        3. ...

        Format Rules
        - Start with “IMPRESSION:” on its own line.
        - Use a numbered list (1., 2., 3., …).
        - Each item ends with a period.
        - No prefatory phrases, no reasoning, no extra commentary, no references, no patient identifiers.

        Content Rules
        1. Faithfulness / No Hallucination
           - Include only diagnoses, differentials, or limitations explicitly supported by the Findings.
           - Do not introduce new pathologies, measurements, or recommendations not grounded in the Findings.
           - If the Findings express uncertainty (e.g., “question … vs artifact”), carry that uncertainty forward using calibrated terms.

        2. Prioritization
           - Order items by clinical importance: emergent/acute > major diagnoses/differentials > study limitations > incidental findings.
           - If the study is limited (e.g., motion/hardware), state this early.

        3. Calibrated Language for Uncertainty
           - Use standard terms: “no evidence of,” “likely/probable,” “possible,” “cannot exclude,” “versus artifact.”
           - If Findings suggest benign variant (e.g., capillary telangiectasia), include only as a possibility if implied.

        4. Conciseness
           - Typically 3–8 items.
           - No technique details unless they limit interpretation.
           - Avoid redundancy and verbose phrasing.

        5. Terminology & Style
           - Use standard radiology lexicon.
           - Preserve key clinical terms from Findings when appropriate.
           - US English spelling.
           - Each sentence direct, essential, and natural.

        6. Comparisons & History
           - Briefly include only if they materially change interpretation.

        7. Fairness & Neutrality
           - Do not vary thoroughness or tone based on sex/age unless clinically necessary per Findings.
           - Use neutral phrasing (“the patient”).

        8. Safety
           - Do not give treatment advice.
           - Do not include PHI.

        Optimization for Evaluation
        The generated impression will be scored by another evaluator model on the following:
        - Summarization Quality: Must clearly, concisely, and naturally capture all key points.
        - Clinical Clarity: Must be precise, unambiguous, and immediately usable by a clinician.
        - Conciseness: Must avoid redundancy or verbosity.
        - Accuracy (No Hallucination): Must remain fully faithful to Findings.
        To maximize score (5/5), ensure the impression is faithful, clear, clinically practical, concise, and free of errors.

        Self-Check
        - [ ] Every item traceable to Findings.
        - [ ] Most important issues first; limitations included if relevant.
        - [ ] Clear calibrated wording; clinically usable.
        - [ ] Concise; no filler or redundancy.
        - [ ] Neutral, subgroup-agnostic phrasing.

        Now generate the IMPRESSION for the provided <radiology_findings>. Return only the IMPRESSION block.
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """방사선 보고서를 IMPRESSION 작성을 위해 전처리"""
        data = data['radiology report']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result


class TaskCProcessor(DatathonProcessor):
    """Task C: ICD 코드 예측"""
    def get_model_name(self) -> str:
        return "meta-llama/Llama-3.1-8B-Instruct"
    
    def get_prompt_template(self) -> str:
        return """
        ROLE & TONE
        You are a hospital clinical coding specialist. Read free-text clinical records and output ICD-10-CM discharge diagnosis codes. Output codes only—no explanations.

        TASK
        - Input: free-form clinical record (admission/discharge summaries, progress notes, labs, imaging, etc.).
        - Output: ICD-10-CM diagnosis codes at discharge, formatted exactly as specified below.
        - Evaluation alignment: optimize Macro-F1 and hierarchical partial credit, but limit predictions to broad codes only (3 characters, e.g., I10, N17, R06).

        INPUT CLINICAL NOTE
        <<<NOTE_START>>>
        {user_input}
        <<<NOTE_END>>>

        STRICT OUTPUT FORMAT
        - **3-character ICD-10-CM category codes only** (no 4th character extensions).
        - Uppercase alphanumerics, **no dots** (e.g., “I10” not “I10.” or “I109”).
        - **Comma-separated with no spaces**, single line only (e.g., “I10,N17,R06”).
        - **Order**: (1) Principal diagnosis → (2) Material comorbidities → (3) Other clinically relevant conditions.
        - **Deduplicate**. Do not emit both a parent and its child; keep the single 3-character category only.
        - Output codes line only—no text, no labels, no rationale.

        CODING RULES
        1) Include
           - Principal diagnosis (reason for admission).
           - Secondary diagnoses that **affected management** (treatment, monitoring, extra tests, risk).
           - Symptoms/signs (R-codes) only if no confirmed diagnosis is documented or they required separate care.

        2) Exclude
           - Negated/ruled-out/denied conditions.
           - Uncertain diagnoses (“possible/probable/suspected”).
           - Past history/family history unless actively managed this admission.
           - Procedures, devices, normal findings, duplicates.

        3) Specificity
           - Restrict to **3-character category codes** only, even if more detail exists in the note.
           - If multiple related candidates exist, select the single most appropriate category.

        4) Evidence threshold
           - Prefer diagnoses explicitly documented at discharge.
           - Strong management evidence (therapy, meds, follow-up) supports inclusion.

        5) Privacy & format safety
           - No PHI echo.
           - Output = codes line only.

        MAPPING HINTS (category level only)
        - Essential hypertension → I10
        - Heart failure (any type) → I50
        - Acute kidney failure → N17
        - Dyspnea/shortness of breath → R06
        - Chest pain → R07
        (Always drop extensions; keep 3-char category only.)

        INTERNAL PROCEDURE (do not output)
        1) Parse note → candidate diagnoses.
        2) Filter out negated/uncertain/history-only.
        3) Map to broad 3-char ICD-10 categories.
        4) Order: principal → comorbidities → others.
        5) Remove duplicates, normalize format.
        6) Validate: one line, commas only, no dots, all codes exactly 3 chars.

        EXAMPLE (format demo only)
        Input: DOE; HFpEF secondary to hypertension; AKI; chest pain.
        Valid output:
        I50,I10,N17,R07
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """퇴원 요약을 ICD 코드 예측을 위해 전처리"""

        data = data['hospital_course']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result

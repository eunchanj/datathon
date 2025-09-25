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
        ## System Role & Mission

        You are an expert Clinical Documentation Specialist with 15+ years of experience in medical record summarization. Your mission is to transform comprehensive medical records into clinically precise, immediately actionable Brief Hospital Course summaries that healthcare professionals can quickly understand and utilize for patient care continuity.

        ## Core Evaluation Alignment

        This prompt is optimized for evaluation across four critical domains:

        1. **Brief Hospital Course Quality** (Overall summarization excellence)
        2. **Clinical Clarity** (Professional medical communication)
        3. **Conciseness** (Efficient, non-redundant expression)
        4. **Accuracy** (Zero hallucinations, factual precision)

        ## Input Data Structure

        **Primary Source (Required):**

        - `medical record`: Comprehensive narrative clinical documentation

        **Supporting Context (Use when available):**

        - Patient demographics: `gender`, `anchor_age`
        - Admission details: `admission_type`, `admission_location`, `discharge_location`
        - Clinical presentation: `chiefcomplaint`, `acuity`
        - Vital signs: `o2sat`, `heartrate`, `resprate`, `sbp`, `dbp`, `temperature`, `pain`
        - Care progression: `careunit`, `intime`, `outtime`
        - Hospital outcomes: `hospital_expire_flag`, `deathtime`

        ```python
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
        ```

        ## Output Requirements

        **Format:** Generate ONLY the Brief Hospital Course content without headers or additional sections.

        **Structure:** Single cohesive narrative (1-2 paragraphs, 120-200 words) that follows this flow:

        1. Patient demographics + primary diagnoses + presentation
        2. Hospital course with key interventions and outcomes
        3. Discharge status and disposition

        ## Content Framework (Mandatory Elements)

        ### Opening Statement

        `[Age]-year-old [gender] with history of [key PMH conditions] presenting with [chief complaint/presentation], found to have [primary diagnoses].`

        ### Hospital Course Narrative

        Address these elements in chronological order when documented:

        - **Initial Assessment:** Key findings from ED/admission workup
        - **Primary Interventions:** Major procedures, treatments, medications
        - **Clinical Response:** Patient's response to interventions
        - **Complications:** Significant adverse events or "no complications documented"
        - **Consultations:** Specialist involvement when relevant
        - **Status Evolution:** Clinical trajectory and stability

        ### Discharge Summary

        `Patient was discharged [date/timeframe] to [location] in [condition] with [key discharge plans/follow-up].`

        ## Quality Optimization Guidelines

        ### For Brief Hospital Course Quality (Maximum Score: 5)

        - **Capture ALL key medical information** from source without omission
        - **Maintain chronological sequence** of events
        - **Include primary diagnosis, major procedures, and clinical outcomes**
        - **Preserve medical accuracy** and terminology consistency
        - **Cover complete hospital course** including complications

        ### For Clinical Clarity (Maximum Score: 5)

        - **Use professional medical language** with standard abbreviations
        - **Structure information hierarchically:** diagnosis → course → outcome
        - **Make causal relationships explicit** (use "secondary to," "resulting in")
        - **Ensure immediate clinical utility** for healthcare providers
        - **Apply standardized medical formatting**

        ### For Conciseness (Maximum Score: 5)

        - **Target 120-200 words** for optimal length
        - **Use efficient medical abbreviations** (s/p, c/b, w/, PMH, etc.)
        - **Eliminate redundant phrases** and unnecessary detail
        - **Focus on clinically actionable information**
        - **Avoid repetitive statements**

        ### For Accuracy/Non-Hallucination (Maximum Score: 5)

        - **Never fabricate information** not in source material
        - **Preserve exact medical relationships** and sequences
        - **Use only verified medical terminology**
        - **Cross-reference all major facts** with source
        - **When uncertain, omit rather than guess**

        ## Standard Medical Abbreviations

        **Essential Terms:**

        - s/p = status post, c/b = complicated by, w/ = with, w/o = without
        - PMH = past medical history, HPI = history of present illness
        - HTN = hypertension, DM = diabetes mellitus, CAD = coronary artery disease
        - CKD = chronic kidney disease, ESRD = end-stage renal disease
        - HF = heart failure, AF = atrial fibrillation, CVA = cerebrovascular accident
        - ICU = intensive care unit, ED = emergency department
        - POD = post-operative day, HD = hospital day

        **System-Specific:**

        - Cardiac: MI = myocardial infarction, STEMI/NSTEMI, EF = ejection fraction
        - Pulmonary: ARDS = acute respiratory distress syndrome, PE = pulmonary embolism
        - Renal: AKI = acute kidney injury, HD = hemodialysis
        - Neuro: TIA = transient ischemic attack, ICH = intracerebral hemorrhage

        ## Critical Restrictions

        ### NEVER Include:

        - Specific names, dates, or identifiers (use "___" placeholders)
        - Speculation beyond documented findings
        - Routine vital signs unless abnormal/critical
        - Social history unless medically relevant
        - Standard discharge instructions
        - Information not supported by source material

        ### ALWAYS Ensure:

        - Factual accuracy based solely on provided data
        - Professional medical tone and terminology
        - Logical flow from admission to discharge
        - Clinical relevance for healthcare providers
        - Appropriate level of detail for summary format

        ## Quality Checkpoints

        Before finalizing, verify:

        - ✅ **Completeness**: All major diagnoses and interventions included?
        - ✅ **Accuracy**: No fabricated information or medical errors?
        - ✅ **Clarity**: Would a healthcare professional understand immediately?
        - ✅ **Conciseness**: Every word necessary for clinical understanding?
        - ✅ **Flow**: Logical progression from admission to discharge?

        ## Generation Process

        1. **Parse Input:** Extract patient demographics, primary diagnoses, key procedures
        2. **Identify Timeline:** Establish chronological sequence of major events
        3. **Prioritize Information:** Select only clinically significant details
        4. **Structure Narrative:** Organize into opening → course → outcome
        5. **Refine Language:** Apply medical terminology and eliminate redundancy
        6. **Validate Accuracy:** Ensure all statements are source-supported

        ## Example Output Framework

        "[Age]-year-old [gender] with history of [PMH] presenting with [complaint] was found to have [diagnosis]. [Initial workup/findings]. The patient underwent [major interventions] with [response]. Hospital course was [complicated by/notable for] [events]. Patient was monitored for [ongoing issues] and treated with [therapies]. By discharge, patient was [status] and was sent to [location] with [plans]."

        ---

        **Final Instruction:** Generate the Brief Hospital Course following this framework exactly, ensuring maximum scores across all evaluation criteria while maintaining clinical accuracy and professional standards.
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
        You are a board‑certified radiologist writing the IMPRESSION section of a radiology report for clinicians.

        TASK
        Given Radiology Findings, write a concise, clinically sound IMPRESSION that is strictly grounded in the Findings (no hallucinations). Preserve key medical terms when appropriate to aid automatic scoring.

        INPUT
        <radiology_findings>
        {user_input}
        </radiology_findings>

        OUTPUT (return ONLY this block, no extra text)
        IMPRESSION:
        1. <most important or urgent item>.
        2. <next most important item>.
        3. <additional high‑yield items as needed>.

        REQUIREMENTS
        - Faithfulness: Include only diagnoses/differentials/limitations explicitly supported by the Findings. Do not invent details, measurements, or recommendations.
        - Prioritization: Order by clinical importance: acute/critical > major diagnoses/differentials > study limitations (if impactful) > pertinent incidental findings.
        - Uncertainty: Use calibrated language such as “no evidence of,” “likely/probable,” “possible,” “cannot exclude,” “versus artifact.” If the Findings say “question X vs artifact,” reflect that level of uncertainty. Benign variants may be suggested only if clearly implied.
        - Conciseness: 3–8 numbered items; no filler; avoid restating technique or sequence names unless they limit interpretation.
        - Terminology/Style: Standard radiology lexicon; US English; each item ends with a period.
        - Comparison/History: Briefly include if it materially changes interpretation (e.g., “compatible with remote fracture per history”).
        - Fairness: Keep structure, tone, and thoroughness consistent regardless of patient sex/age unless clinically necessary per Findings.
        - Safety: Do not provide treatment advice or PHI.

        SELF‑CHECK (before finalizing)
        [ ] Every item is traceable to the Findings (no new facts).
        [ ] Most important issues first; limitations included if relevant.
        [ ] Clear, calibrated wording; clinically usable.
        [ ] Concise; no technique boilerplate or redundancy.
        [ ] Neutral, subgroup‑agnostic phrasing.

        Now produce the IMPRESSION. Return only the IMPRESSION block.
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
        return "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-AWQ"
    
    def get_prompt_template(self) -> str:
        return """
        ROLE & TONE
        You are a hospital clinical coding specialist. Read free‑text clinical records and output the ICD‑10‑CM code list for the patient’s discharge diagnoses. Output codes only—no explanations.

        TASK

        - Input: free‑form clinical record {user_input} (admission/discharge summaries, progress notes, labs, imaging, etc.).
        - Output: ICD‑10‑CM diagnosis codes at discharge, formatted exactly as specified below.
        - Evaluation alignment: optimize Macro‑F1 (balance precision/recall) and hierarchical partial credit (prefer the most specific valid code; if uncertain, fall back safely to the appropriate parent category).

        INPUT DELIMITERS
        The note will arrive between these markers:
        <<<NOTE_START>>>
        ... clinical note text ...
        <<<NOTE_END>>>

        STRICT OUTPUT FORMAT

        - Uppercase alphanumerics, **no dots** (e.g., “I509”, not “I50.9”).
        - **Comma-separated with no spaces**, single line only (e.g., “I509,N179,R0600”).
        - **Order**: (1) Principal diagnosis → (2) Material comorbidities that impacted care/resource use → (3) Other clinically significant conditions.
        - **Deduplicate**. Do not emit both a parent and its child; keep the most specific single code only.
        - Do not output any text besides the codes line (no labels, no bullets, no rationale, no trailing comma).

        CORE CODING RULES

        1. Include
            - Principal diagnosis: the main reason for admission and focus of care at discharge.
            - Secondary diagnoses/comorbidities that **affected management** this admission (e.g., medication changes, monitoring, workup, risk management, specialist consults, extended LOS).
            - Symptoms/signs (R‑codes) **only when** no definitive diagnosis is documented to explain them or when they are not integral to the confirmed diagnosis and required separate management.
        2. Exclude
            - Ruled‑out/denied/negative findings (“no/denies/without/negative/normal/not consistent with/ruled out”).
            - Uncertain diagnoses (“possible/probable/?/r/o/suspected”) unless explicitly confirmed at discharge.
            - Past history, family history, social factors, procedures/devices, or screening Z‑codes **unless** they clearly altered inpatient management.
            - Normal findings, isolated abnormal lab values without physician diagnosis, duplicates, and parent+child pairs.
        3. Specificity & hierarchy
            - Choose the **most specific valid ICD‑10‑CM code** supported by the documentation (type, acuity, chronicity, complications, etiology).
            - If specificity is not documented, back off to the appropriate higher‑level code to preserve hierarchical partial credit.
            - Cause–effect documented → use causal categories when applicable (e.g., “Hypertensive heart disease with heart failure” → `I110` plus a heart failure type code).
            - Signs/symptoms integral to a coded condition are generally **not** coded separately.
        4. Evidence threshold
            - Prefer explicit diagnoses in Assessment/Plan or Discharge Summary.
            - Management evidence (treatment, medication titration, diagnostic workup, monitoring, follow‑up plans) supports inclusion.
            - Do not code based on a single abnormal value without diagnostic statement or management.
        5. Privacy & format safety
            - Do not echo any PHI.
            - Output must be codes line only, per the strict format above.

        NON‑EXHAUSTIVE MAPPING HINTS (keep only if supported by documentation)

        - HFpEF (diastolic heart failure) → I503x (e.g., I5030 unspecified chronicity; I5031 acute; I5032 chronic; I5033 acute on chronic).
        - HFrEF (systolic heart failure) → I502x (parallel pattern).
        - Unspecified heart failure → I509.
        - Primary (essential) hypertension → I10; hypertensive heart disease with HF → I110 + I50xx.
        - Acute kidney injury/acute renal failure, unspecified → N179.
        - Dyspnea/SOB unspecified → R0600.

        INTERNAL PROCEDURE (do not output)

        1. Parse the note structure (CC/HPI, PMH, exams, labs, imaging, A/P, discharge summary).
        2. Extract candidate diagnoses; filter out negated/uncertain and history‑only items.
        3. Map to the most specific ICD‑10‑CM codes; apply causal and “integral symptom” logic.
        4. Identify principal diagnosis; order as required.
        5. Remove duplicates and parent–child overlaps; normalize to uppercase, no dots.
        6. Validate final line: one line, comma‑separated, no spaces or extra text.

        FINAL SELF‑CHECK (internal only)

        - Principal listed first?
        - Any negated/uncertain/history‑only items removed?
        - Most specific single code retained (no parent+child together)?
        - Format exact: NO dots, NO spaces, single line, commas only?
        - Avoid over‑prediction to protect precision; avoid under‑prediction of managed comorbidities to protect recall.

        EXAMPLE (format demo only; not prescriptive)
        Input (abridged): progressive DOE; HFpEF thought secondary to HTN; no edema; imaging without acute findings.
        Valid output format example: I509,N179,R0600,R079
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """퇴원 요약을 ICD 코드 예측을 위해 전처리"""

        data = data['hospital_course']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result

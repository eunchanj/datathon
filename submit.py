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
        당신은 의료 전문가입니다. 다음 의료 기록을 바탕으로 Brief Hospital Course를 작성해주세요.
        
        의료 기록:
        {user_input}
        
        위 의료 기록을 바탕으로 환자의 Brief Hospital Course를 간결하고 명확하게 작성해주세요. 영어로 작성하세요.
        주요 진단, 치료 과정, 경과를 포함하여 작성하세요:
        """
    
    async def preprocess_data(self, data: Any) -> str:
        """의료 기록을 Brief Hospital Course 작성을 위해 전처리"""
        data = data['medical record']
        return {'user_input': str(data)}
    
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
        당신은 방사선과 전문의입니다. 다음 방사선 검사 보고서를 바탕으로 IMPRESSION을 작성해주세요.
        
        방사선 검사 보고서:
        {user_input}
        
        위 검사 결과를 바탕으로 의학적으로 정확한 IMPRESSION을 작성해주세요.
        주요 소견과 임상적 의미를 포함하여 작성하세요:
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
        당신은 의료 코딩 전문가입니다. 다음 퇴원 요약을 바탕으로 적절한 ICD 코드를 예측해주세요.
        
        퇴원 요약:
        {user_input}
        
        위 퇴원 요약을 바탕으로 적절한 ICD 코드를 예측해주세요.
        예시 1 : E11, I10, M545, J069, F329
        예시 2 : A09, C34
        예시 3 : F32.9
        
        ICD 코드:"""
    
    async def preprocess_data(self, data: Any) -> str:
        """퇴원 요약을 ICD 코드 예측을 위해 전처리"""

        data = data['hospital_course']
        return {'user_input': str(data)}
    
    async def postprocess_result(self, result: str) -> str:
        """결과 정리"""
        result = result.strip()
        return result

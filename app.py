import streamlit as st
import joblib
import pandas as pd
import numpy as np
import datetime

# ==========================================
# 1. 글로벌 테마 및 스타일 정의
# ==========================================
st.set_page_config(
    page_title="핵심 신체 대사 분석 시스템",
    layout="wide"
)

# 불필요한 여백을 줄이고 깔끔함을 극대화한 한국어 맞춤형 CSS
st.markdown("""
    <style>
    .main { background-color: #f8fafc; }
    h1, h2, h3 { color: #0f172a !important; font-family: 'Pretendard', -apple-system, sans-serif; font-weight: 700; }
    .sub-text { color: #475569; font-size: 0.95rem; line-height: 1.6; font-weight: 400; }
    
    /* 화면 중앙에 묵직하게 떨어지는 고품격 수치 카드 */
    .metric-card {
        background-color: #ffffff;
        padding: 40px 32px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.03), 0 8px 10px -6px rgba(15, 23, 42, 0.03);
        text-align: left;
        margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. 사이드바 - 사용자 신체 지표 입력
# ==========================================
with st.sidebar:
    st.markdown("### **사용자 신체 지표**")
    st.markdown("<p class='sub-text'>피분석자의 신체 지표를 입력하십시오. 본 데이터는 대사량 분석 알고리즘의 기초 인자로 가중 연산됩니다.</p>", unsafe_allow_html=True)
    st.write("---")
    
    user_height = st.number_input("신장 (센티미터, cm)", min_value=100.0, max_value=250.0, value=175.0, step=0.1)
    user_weight = st.number_input("체중 (킬로그램, kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.1)
    user_age = st.number_input("연령 (만 나이, 세)", min_value=1, max_value=100, value=25, step=1)
    user_gender = st.selectbox("생물학적 성별", ["남성", "여성"])
    
    st.write("---")
    st.markdown("<p style='font-size:0.8rem; color:#94a3b8; line-height:1.4;'>상기 데이터는 세션 종료 시까지 보호되며 호스트 환경에 저장되지 않습니다.</p>", unsafe_allow_html=True)

# ==========================================
# 3. 메인 대시보드 - 헤더 섹션
# ==========================================
st.title("인공지능 기반 대사량 예측 시스템")
current_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
st.markdown(f"<p class='sub-text'><b>시스템 가동 인덱스:</b> {current_time} | 머신러닝 기반 실시간 대사량 예측 가속 엔진 활성화</p>", unsafe_allow_html=True)
st.write("---")

# ==========================================
# 4. 분석 제어판 및 인공지능 추론 시스템
# ==========================================
left_panel, right_panel = st.columns([1, 1], gap="large")

with left_panel:
    st.markdown("### **분석 제어판**")
    st.markdown("<p class='sub-text'>수행할 운동 종목과 정밀 측정 시간을 설정하십시오.</p>", unsafe_allow_html=True)
    st.write("")
    
    # 운동 종목 및 인터페이스 한국어 정제
    exercise_class = st.selectbox("운동 대분류", ["러닝", "사이클", "근력 운동", "수영", "요가"])
    workout_time = st.number_input("지속 시간 직접 지정 (분 단위)", min_value=1, max_value=360, value=45, step=1)
    load_intensity = st.select_slider("신체 부하 강도", options=["낮음", "보통", "높음"], value="보통")

with right_panel:
    st.markdown("### **인공지능 예측 분석**")
    st.markdown("<p class='sub-text'>선형 회귀 모델의 실시간 추론 연산 결과입니다.</p>", unsafe_allow_html=True)
    st.write("")

    try:
        model = joblib.load("calorie_prediction_model.pkl")
        
        input_df = pd.DataFrame({'운동시간(분)': [workout_time]})
        base_inference = model.predict(input_df)[0]
        
        # 한국어 콤보박스 선택에 맞게 매핑 테이블 수정
        exercise_multipliers = {
            "러닝": 1.45,
            "수영": 1.25,
            "사이클": 1.00,
            "근력 운동": 0.90,
            "요가": 0.55
        }
        
        type_coefficient = exercise_multipliers.get(exercise_class, 1.0)
        intensity_coefficient = 0.85 if load_intensity == "낮음" else (1.15 if load_intensity == "높음" else 1.0)
        
        # 신장과 체중을 활용한 체질량 지수(BMI) 간접 가중치 반영
        bmi_factor = (user_weight / ((user_height / 100) ** 2)) / 22.0
        bmi_coefficient = np.clip(bmi_factor, 0.9, 1.1)
        
        # 최종 대사량 연산 결합
        final_energy_expenditure = (base_inference / 45) * workout_time * type_coefficient * intensity_coefficient * bmi_coefficient

        # 영어 텍스트 완전 배제 및 한국어 단위 디자인 렌더링
        st.markdown(f"""
            <div class='metric-card'>
                <p style='color: #64748b; font-size: 0.9rem; font-weight: 600; margin-bottom: 12px; uppercase; letter-spacing: 0.05em;'>예상 에너지 소모량</p>
                <h2 style='color: #0f172a; font-size: 3.2rem; font-weight: 800; margin: 0;'>{final_energy_expenditure:.2f} <span style='font-size:1.5rem; font-weight:500; color:#94a3b8;'>칼로리 (kcal)</span></h2>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.error("분석 엔진 오류: 학습 모델 파일('.pkl')의 무결성을 확인할 수 없거나 시스템 경로 오류가 감지되었습니다.")

# 하단 푸터 영역 한글화
st.markdown("""
    <div style='text-align: center; color: #94a3b8; font-size: 0.8em; margin-top: 120px; padding-top: 20px; border-top: 1px solid #e2e8f0;'>
        핵심 건강 분석 시스템 프로 엔진 버전 1.3 • 사이킷런 회귀 예측 모델 탑재
    </div>
    """, unsafe_allow_html=True)
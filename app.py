
import pandas as pd
import numpy as np
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("student_placement_prediction_dataset_2026.csv")


df.drop(columns=["student_id"], inplace=True)
df.dropna(inplace=True)


categorical_cols = ["gender", "branch", "college_tier", "volunteer_experience"]

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le


target_encoder = LabelEncoder()
df["placement_status"] = target_encoder.fit_transform(df["placement_status"])


X = df.drop(columns=["placement_status", "salary_package_lpa"])
y = df["placement_status"]


feature_columns = X.columns


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


st.title("AI Career Coach & Virtual Tutor")

st.write(f"Model Accuracy: {accuracy:.2f}")

st.header("Enter Student Academic Details")


age = st.slider("Age", 17, 30, 21)
gender = st.selectbox("Gender", ["Male", "Female"])
cgpa = st.slider("CGPA", 0.0, 10.0, 7.0)
branch = st.selectbox("Branch", ["CSE", "IT", "ECE", "EEE", "Mechanical", "Civil"])
college_tier = st.selectbox("College Tier", ["Tier 1", "Tier 2", "Tier 3"])

internships = st.number_input("Internships Count", 0, 10)
projects = st.number_input("Projects Count", 0, 10)
certifications = st.number_input("Certifications Count", 0, 20)

coding = st.slider("Coding Skill Score", 0, 100)
aptitude = st.slider("Aptitude Score", 0, 100)
communication = st.slider("Communication Skill Score", 0, 100)
logical = st.slider("Logical Reasoning Score", 0, 100)

hackathons = st.number_input("Hackathons Participated", 0, 20)
github = st.number_input("GitHub Repos", 0, 50)
linkedin = st.number_input("LinkedIn Connections", 0, 2000)

mock = st.slider("Mock Interview Score", 0, 100)
attendance = st.slider("Attendance %", 0, 100)
backlogs = st.number_input("Backlogs", 0, 10)

extra = st.slider("Extracurricular Score", 0, 100)
leadership = st.slider("Leadership Score", 0, 100)

volunteer = st.selectbox("Volunteer Experience", ["Yes", "No"])

sleep = st.slider("Sleep Hours", 0, 12)
study = st.slider("Study Hours per Day", 0, 12)


if st.button("Predict Career Path"):


    try:
        gender_val = label_encoders["gender"].transform([gender])[0]
        branch_val = label_encoders["branch"].transform([branch])[0]
        tier_val = label_encoders["college_tier"].transform([college_tier])[0]
        volunteer_val = label_encoders["volunteer_experience"].transform([volunteer])[0]
    except:
        st.error("Encoding error. Please check input values.")
        st.stop()

    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender_val,
        "cgpa": cgpa,
        "branch": branch_val,
        "college_tier": tier_val,
        "internships_count": internships,
        "projects_count": projects,
        "certifications_count": certifications,
        "coding_skill_score": coding,
        "aptitude_score": aptitude,
        "communication_skill_score": communication,
        "logical_reasoning_score": logical,
        "hackathons_participated": hackathons,
        "github_repos": github,
        "linkedin_connections": linkedin,
        "mock_interview_score": mock,
        "attendance_percentage": attendance,
        "backlogs": backlogs,
        "extracurricular_score": extra,
        "leadership_score": leadership,
        "volunteer_experience": volunteer_val,
        "sleep_hours": sleep,
        "study_hours_per_day": study
    }])


    input_df = input_df[feature_columns]


    input_scaled = scaler.transform(input_df)


    prediction = model.predict(input_scaled)[0]


    st.subheader("Result")

    if prediction == 1:
        st.success("High Placement Probability")

        if coding > 85 and projects >= 3:
            st.write("Career: Software Engineer / Full Stack Developer")
        elif coding > 80 and logical > 80:
            st.write("Career: Data Scientist / AI Engineer")
        elif communication > 80:
            st.write("Career: Business Analyst / Consultant")
        elif aptitude > 85:
            st.write("Career: Finance / Banking Analyst")
        else:
            st.write("Career: IT Professional / General Tech Roles")

    else:
        st.error("Low Placement Probability")

        st.subheader("Personal Tutor Advice")

        if coding < 60:
            st.write("Improve coding (DSA + projects)")
        if communication < 60:
            st.write("Practice communication (mock interviews)")
        if internships < 2:
            st.write("Gain internship experience")
        if projects < 3:
            st.write("Build projects")
        if aptitude < 60:
            st.write("Improve aptitude skills")

        st.write("Focus on skill-building before placements")
import json
import os
from groq import Groq
from schemas import CourseEnrichment, get_groq_json_schema

MODEL_NAME = "openai/gpt-oss-20b"  # Fast, supports strict JSON schema on Groq
AUTO_APPROVE_THRESHOLD = 0.85


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to .env or Streamlit Secrets.")
    return Groq(api_key=api_key)


def enrich_course_row(client: Groq, row: dict, target_lang: str = "Urdu") -> dict:
    raw_prompt = f"""
You are an EdTech curriculum catalog enrichment engine.
Analyze ONLY the provided raw course data. Do not invent facts or prerequisites not implied by the text.

Course ID: {row.get('course_id', '')}
Raw Title: {row.get('raw_title', '')}
Raw Difficulty: {row.get('raw_difficulty', '')}
Credit Hours: {row.get('credit_hours', '')}
Syllabus Text: {row.get('syllabus_text', '')}
Quiz Sample: {row.get('quiz_sample', '')}

Tasks:
1. Extract normalized subject, topic_tags, difficulty_level, bloom_level, estimated_hours, and prerequisites.
2. Write a clean, grounded approved_summary (2-3 sentences) and include an exact source_quote.
3. Translate approved_summary into {target_lang} in translated_summary_ur, keeping technical terms clear.
4. Set syllabus_quiz_conflict = True if quiz_sample tests topics or a difficulty level that contradict syllabus_text or raw_difficulty. Explain briefly in conflict_reason.
5. Assign a realistic confidence_score (0.0 to 1.0). Lower it if key syllabus details are missing or contradictory.
""".strip()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "Extract structured EdTech catalog metadata accurately."},
            {"role": "user", "content": raw_prompt},
        ],
        temperature=0.1,
        response_format={
            "type": "json_schema",
            "json_schema": get_groq_json_schema(),
        },
    )

    content = response.choices[0].message.content
    enriched = CourseEnrichment.model_validate_json(content)

    # Deterministic guardrail checks
    flags = []
    if enriched.syllabus_quiz_conflict:
        flags.append(f"Syllabus/Quiz Conflict: {enriched.conflict_reason}")
    if not row.get("syllabus_text") or len(str(row.get("syllabus_text")).strip()) < 20:
        flags.append("Missing or too-short syllabus text")
    if enriched.estimated_hours <= 0 or enriched.estimated_hours > 200:
        flags.append(f"Suspicious estimated_hours ({enriched.estimated_hours})")
    if enriched.confidence_score < AUTO_APPROVE_THRESHOLD:
        flags.append(f"Low confidence ({enriched.confidence_score:.2f})")

    status = "Needs Review" if flags else "Auto-Approved"

    return {
        "course_id": row.get("course_id", ""),
        "raw_title": row.get("raw_title", ""),
        "status": status,
        "flags": " | ".join(flags) if flags else "None",
        "subject": enriched.subject,
        "topic_tags": ", ".join(enriched.topic_tags),
        "difficulty_level": enriched.difficulty_level,
        "bloom_level": enriched.bloom_level,
        "estimated_hours": enriched.estimated_hours,
        "prerequisites": ", ".join(enriched.prerequisites),
        "confidence_score": round(enriched.confidence_score, 2),
        "approved_summary": enriched.approved_summary,
        "translated_summary_ur": enriched.translated_summary_ur,
        "source_quote": enriched.source_quote,
    }

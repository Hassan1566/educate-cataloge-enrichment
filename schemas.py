from typing import List, Literal
from pydantic import BaseModel, ConfigDict, Field


class CourseEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(description="Primary academic subject, e.g., Computer Science, Mathematics.")
    topic_tags: List[str] = Field(description="3 to 6 concise normalized topic tags.")
    difficulty_level: Literal["Beginner", "Intermediate", "Advanced"]
    bloom_level: Literal["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
    estimated_hours: int = Field(description="Estimated total study hours inferred from syllabus.")
    prerequisites: List[str] = Field(description="Prerequisite topics or course codes mentioned in raw text.")
    approved_summary: str = Field(
        description="Clean 2-3 sentence catalog description strictly grounded in the source text."
    )
    source_quote: str = Field(
        description="Exact short quote from the raw syllabus supporting the summary and level."
    )
    translated_summary_ur: str = Field(
        description="Accurate Urdu translation of approved_summary preserving technical English terms."
    )
    confidence_score: float = Field(
        description="Self-assessed confidence between 0.0 and 1.0 based on completeness of raw text."
    )
    syllabus_quiz_conflict: bool = Field(
        description="True if the quiz_sample contradicts the syllabus_text difficulty or topics."
    )
    conflict_reason: str = Field(
        description="Brief explanation if a conflict or missing critical field exists, else 'None'."
    )


def get_groq_json_schema() -> dict:
    """Returns a Groq strict-mode compatible JSON schema."""
    schema = CourseEnrichment.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}).keys())
    return {
        "name": "course_enrichment",
        "strict": True,
        "schema": schema,
    }

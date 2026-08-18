import re

_GRADE_TOKEN_PATTERN = re.compile(r"\b(gpa|cgpa|grade)\b", re.IGNORECASE)
_GERMAN_REQUEST_PATTERN = re.compile(r"\bgerman\b", re.IGNORECASE)
_CONVERSION_INTENT_PATTERN = re.compile(
    r"\b(convert|conversion|equivalent|equivalence|calculate|translated?)\b",
    re.IGNORECASE,
)

_STANDALONE_GRADE_PATTERN = re.compile(
    r"(?:gpa|cgpa|grade)[^0-9]{0,30}(?:is|=|:)?\s*(?P<grade>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_GPA_SCALE_PATTERNS = [
    re.compile(r"(?P<grade>\d+(?:\.\d+)?)\s*/\s*(?P<max>\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?P<grade>\d+(?:\.\d+)?)\s*(?:out of)\s*(?P<max>\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?P<grade>\d+(?:\.\d+)?)\s*(?:on|in)\s*(?:a\s*)?(?P<max>\d+(?:\.\d+)?)\s*(?:scale)?", re.IGNORECASE),
]

_PASS_GRADE_PATTERN = re.compile(
    r"(?:pass(?:ing)?(?:\s*grade|\s*mark)?|minimum(?:\s*passing)?(?:\s*grade|\s*mark)?)\s*(?:is|=|:)?\s*(?P<pass>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_COUNTRY_SCALE_HINTS = {
    "bangladesh": ["4.0", "5.0"],
    "india": ["10.0", "4.0"],
    "pakistan": ["4.0"],
    "nepal": ["4.0", "10.0"],
}


def _extract_grade_and_scale(question: str) -> tuple[float, float] | None:
    for pattern in _GPA_SCALE_PATTERNS:
        match = pattern.search(question)
        if match:
            return float(match.group("grade")), float(match.group("max"))
    return None


def _extract_standalone_grade(question: str) -> float | None:
    match = _STANDALONE_GRADE_PATTERN.search(question)
    if match:
        return float(match.group("grade"))
    return None


def _extract_pass_grade(question: str) -> float | None:
    match = _PASS_GRADE_PATTERN.search(question)
    if match:
        return float(match.group("pass"))
    return None


def _country_scale_suggestion(question: str) -> str | None:
    question_lower = question.lower()
    for country, scales in _COUNTRY_SCALE_HINTS.items():
        if country in question_lower:
            joined = " or ".join(scales)
            return f"Since you mentioned {country.title()}, common scales are {joined} depending on the institution."
    return None


def _country_scales(question: str) -> list[float]:
    question_lower = question.lower()
    for country, scales in _COUNTRY_SCALE_HINTS.items():
        if country in question_lower:
            return [float(scale) for scale in scales]
    return []


def _build_scale_options_examples(grade: float | None, question: str) -> str:
    first_option = "4.0"
    second_option = "10.0"
    question_lower = question.lower()

    for country, scales in _COUNTRY_SCALE_HINTS.items():
        if country in question_lower and scales:
            first_option = scales[0]
            if len(scales) > 1:
                second_option = scales[1]
            break

    if grade is None:
        return (
            "Quick options:\n"
            "1) Use 4.0 scale\n"
            "2) Use 10.0 scale\n"
            "3) Provide a custom scale as '<grade>/<max>'."
        )

    return (
        "Quick options:\n"
        f"1) Use {first_option} scale -> '{grade:.2f}/{first_option}'\n"
        f"2) Use {second_option} scale -> '{grade:.2f}/{second_option}'\n"
        "3) Provide a custom scale as '<grade>/<max>'."
    )


def _convert_to_german_gpa(achieved_grade: float, max_grade: float, min_passing_grade: float | None = None) -> float | None:
    if max_grade <= 0:
        return None
    if min_passing_grade is None:
        min_passing_grade = max_grade / 2
    if min_passing_grade < 0 or min_passing_grade >= max_grade:
        return None
    if achieved_grade < 0 or achieved_grade > max_grade:
        return None
    german_gpa = 1 + 3 * (max_grade - achieved_grade) / (max_grade - min_passing_grade)
    return round(german_gpa, 2)


def _is_gpa_conversion_request(question: str) -> bool:
    has_grade_token = bool(_GRADE_TOKEN_PATTERN.search(question))
    asks_german_equivalent = bool(_GERMAN_REQUEST_PATTERN.search(question))
    has_conversion_intent = bool(_CONVERSION_INTENT_PATTERN.search(question))
    mentions_grading_system = "grading system" in question.lower()
    return has_grade_token and asks_german_equivalent and (has_conversion_intent or mentions_grading_system)


def try_answer_gpa_conversion(question: str) -> str | None:
    """Returns a deterministic German GPA conversion answer when requested.

    Uses the modified Bavarian formula:
    German GPA = 1 + 3 * (max_grade - achieved_grade) / (max_grade - minimum_passing_grade)
    """
    if not _is_gpa_conversion_request(question):
        return None

    grade_and_scale = _extract_grade_and_scale(question)
    if grade_and_scale is None:
        standalone_grade = _extract_standalone_grade(question)
        country_hint = _country_scale_suggestion(question)
        if standalone_grade is not None:
            answer = (
                "I can convert this to the German system, but I still need your grading scale. "
                f"You mentioned {standalone_grade:.2f}. Please provide it as '<grade>/<max>' "
                "(for example, '3.98/4.0' or '3.98/10.0'), and optionally the minimum passing grade."
            )
            if country_hint:
                answer += f" {country_hint}"

            suggested_scales = _country_scales(question)
            if suggested_scales:
                estimated_results = []
                for scale in suggested_scales:
                    converted = _convert_to_german_gpa(standalone_grade, scale)
                    if converted is not None:
                        estimated_results.append(f"{converted:.2f} on {scale:.1f} scale")
                if estimated_results:
                    formatted_results = "\n".join(f"- {item}" for item in estimated_results)
                    answer += (
                        "\nEstimated German GPA (assuming 50% minimum passing grade):\n"
                        f"{formatted_results}"
                    )

            answer += f"\n{_build_scale_options_examples(standalone_grade, question)}"
            return answer

        answer = (
            "I can convert GPA to the German system. Please provide your GPA as '<grade>/<max>' "
            "(for example, '3.4/4.0') and optionally the minimum passing grade."
        )
        if country_hint:
            answer += f" {country_hint}"
        answer += f"\n{_build_scale_options_examples(None, question)}"
        return answer

    achieved_grade, max_grade = grade_and_scale
    min_passing_grade = _extract_pass_grade(question)
    assumed_pass_grade = False

    if min_passing_grade is None:
        min_passing_grade = max_grade / 2
        assumed_pass_grade = True

    if max_grade <= 0:
        return "I could not convert this GPA because the maximum grade must be greater than 0."

    if min_passing_grade < 0 or min_passing_grade >= max_grade:
        return "I could not convert this GPA because the minimum passing grade must be between 0 and the maximum grade."

    if achieved_grade < 0 or achieved_grade > max_grade:
        return "I could not convert this GPA because the achieved GPA must be within the stated scale."

    german_gpa = _convert_to_german_gpa(achieved_grade, max_grade, min_passing_grade)
    if german_gpa is None:
        return "I could not convert this GPA because the provided values are invalid for conversion."

    answer = (
        f"Using the modified Bavarian formula, your German GPA is approximately {german_gpa:.2f} "
        f"(from {achieved_grade:.2f}/{max_grade:.2f} with minimum passing grade {min_passing_grade:.2f})."
    )

    if assumed_pass_grade:
        answer += " I assumed the minimum passing grade is 50% of the maximum scale."

    if achieved_grade < min_passing_grade:
        answer += " Your original GPA is below the stated passing threshold, so this should be treated as a non-passing equivalent."

    return answer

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
        return _try_answer_nlp_eligibility(question)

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


_ELIGIBILITY_INTENT_PATTERN = re.compile(
    r"\b(can i|could i|am i|eligible|eligibility|qualif\w*|admit\w*|admission|accept\w*|apply|"
    r"enough|good enough|chance|possible|allowed)\b",
    re.IGNORECASE,
)
_NLP_PROGRAMME_PATTERN = re.compile(r"\bnlp\b|natural language processing", re.IGNORECASE)
_COMPUTATIONAL_LINGUISTICS_PATTERN = re.compile(r"computational\s+linguistics", re.IGNORECASE)
_LINGUISTICS_MEDIA_PATTERN = re.compile(r"linguistic|\bmedia\b|communication", re.IGNORECASE)
_COMPUTER_SCIENCE_PATTERN = re.compile(r"computer\s+science|informatics|\bcs\b", re.IGNORECASE)

# Minimum German grade for the MSc NLP, by Bachelor's subject (programme prerequisites page
# and examination regulations, section 2 "Zugangsvoraussetzungen").
_NLP_MIN_GERMAN_GRADE = {
    "computational linguistics": 2.5,
    "linguistics, communication or media science": 2.3,
    "computer science": 2.3,
}
_NLP_EXTRA_CREDITS = {
    "computational linguistics": "",
    "linguistics, communication or media science": " and at least 20 credits in computer science classes",
    "computer science": " and at least 20 credits in linguistics, media or communication science classes",
}
_CANDIDATE_SCALES = [4.0, 5.0, 10.0]


def _plausible_scale(grade: float, max_grade: float) -> bool:
    return 0 < max_grade <= 100 and 0 <= grade <= max_grade


def _bachelor_subject(question: str) -> str | None:
    if _COMPUTATIONAL_LINGUISTICS_PATTERN.search(question):
        return "computational linguistics"
    if _COMPUTER_SCIENCE_PATTERN.search(question):
        return "computer science"
    if _LINGUISTICS_MEDIA_PATTERN.search(question):
        return "linguistics, communication or media science"
    return None


def _requirement_text(subject: str | None) -> str:
    if subject is not None:
        minimum = _NLP_MIN_GERMAN_GRADE[subject]
        return (
            f"For the MSc NLP, a Bachelor's in {subject} needs a minimum German grade of "
            f"{minimum}{_NLP_EXTRA_CREDITS[subject]}."
        )
    return (
        "For the MSc NLP, the minimum German grade is 2.5 for computational linguistics and "
        "2.3 for linguistics/media/communication science (with at least 20 credits in computer "
        "science) or computer science (with at least 20 credits in linguistics, media or "
        "communication science)."
    )


def _verdict(german_grade: float, subject: str | None) -> str:
    if subject is not None:
        minimum = _NLP_MIN_GERMAN_GRADE[subject]
        if german_grade <= minimum:
            return f"{german_grade:.2f} meets the minimum grade of {minimum} (a lower German grade is better)."
        return f"{german_grade:.2f} is worse than the minimum grade of {minimum} (a lower German grade is better)."
    if german_grade <= 2.3:
        return f"{german_grade:.2f} meets the minimum grade for every accepted degree subject."
    if german_grade <= 2.5:
        return f"{german_grade:.2f} meets the minimum only for a computational linguistics degree (2.5)."
    return f"{german_grade:.2f} is worse than the highest allowed minimum grade (2.5)."


_ELIGIBILITY_FOOTER = (
    "This only covers the grade requirement. The examination board makes the final admission "
    "decision, and the other prerequisites (credits, English proof, deadlines) apply too."
)


def _try_answer_nlp_eligibility(question: str) -> str | None:
    """A grade-based eligibility question for the MSc NLP: the grading scale decides the answer,
    so ask for it when it is missing, otherwise convert the grade to the German scale and
    compare it with the programme's minimum grade."""
    if not (_NLP_PROGRAMME_PATTERN.search(question) and _ELIGIBILITY_INTENT_PATTERN.search(question)):
        return None

    grade_and_scale = _extract_grade_and_scale(question)
    if grade_and_scale is not None and not _plausible_scale(*grade_and_scale):
        grade_and_scale = None
    grade = grade_and_scale[0] if grade_and_scale else _extract_standalone_grade(question)
    if grade is None:
        return None

    subject = _bachelor_subject(question)
    requirement = _requirement_text(subject)

    if grade_and_scale is not None:
        achieved, max_grade = grade_and_scale
        min_pass = _extract_pass_grade(question)
        assumed = min_pass is None
        if assumed:
            min_pass = max_grade / 2
        german = _convert_to_german_gpa(achieved, max_grade, min_pass)
        if german is None:
            return None
        answer = (
            f"{requirement}\n"
            f"Your {achieved:g}/{max_grade:g} converts to a German grade of about {german:.2f} "
            "(modified Bavarian formula"
            + (", assuming the minimum passing grade is 50% of the scale" if assumed else "")
            + f"). {_verdict(german, subject)}"
        )
        if achieved < min_pass:
            answer += " Note that your grade is below the passing threshold of that scale."
        return f"{answer}\n{_ELIGIBILITY_FOOTER}"

    if _GERMAN_REQUEST_PATTERN.search(question):
        if grade < 1.0 or grade > 4.0:
            return (
                "German grades range from 1.0 (best) to 4.0 (lowest pass), so "
                f"{grade:g} is not a German grade. Please tell me your grading scale as "
                "'<grade>/<max>'."
            )
        return f"{requirement}\nYou gave a German grade: {_verdict(grade, subject)}\n{_ELIGIBILITY_FOOTER}"

    lines = [
        f"A GPA of {grade:g} means different things in different grading systems, and Trier "
        "University uses the German scale (1.0 = best, 4.0 = lowest pass). "
        "Which scale is your grade on?",
        requirement,
        f"If {grade:g} is already a German grade: {_verdict(grade, subject)}",
    ]
    for scale in _CANDIDATE_SCALES:
        if grade > scale:
            continue
        german = _convert_to_german_gpa(grade, scale)
        if german is None:
            continue
        if grade < scale / 2:
            lines.append(f"If it is on a {scale:g} scale: it would be below the usual passing grade of {scale / 2:g}.")
        else:
            lines.append(
                f"If it is on a {scale:g} scale: about {german:.2f} in the German system "
                f"(assuming the minimum passing grade is {scale / 2:g}). {_verdict(german, subject)}"
            )
    lines.append(
        "Please reply with your grade and scale, for example '2.9/4.0' (and the minimum passing "
        "grade of your university if you know it)."
        + ("" if subject else " Also tell me your Bachelor's subject.")
    )
    lines.append(_ELIGIBILITY_FOOTER)
    return "\n".join(lines)

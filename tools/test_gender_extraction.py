import re


def extract_gender(text):
    """
    Extract gender only when an explicit, unambiguous label exists.
    Never infer gender from text length.
    """

    text = re.sub(r"\s+", " ", str(text).strip().lower())

    has_female = bool(re.search(r"\bfemale\b", text))
    has_male = bool(re.search(r"\bmale\b", text))

    if has_female and not has_male:
        return "Female"

    if has_male and not has_female:
        return "Male"

    return ""


def test_gender_extraction():
    cases = [
        ("Gender: Female", "Female"),
        ("GENDER: FEMALE", "Female"),
        ("Gender: Male", "Male"),
        ("MALE", "Male"),
        ("FEMALE", "Female"),
        ("Female / Male", ""),
        ("Unknown", ""),
        ("", ""),
        ("Name: Maleesh Kumar", ""),
    ]

    for text, expected in cases:
        actual = extract_gender(text)
        assert actual == expected, (
            f"Input={text!r}, expected={expected!r}, got={actual!r}"
        )

    print(f"All {len(cases)} gender tests passed.")


if __name__ == "__main__":
    test_gender_extraction()
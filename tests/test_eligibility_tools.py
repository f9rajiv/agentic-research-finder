"""Checks for eligibility_tools. Run with: python -m tests.test_eligibility_tools"""

from research_discovery.tools.eligibility_tools import get_eligibility_rules


def rule_ids(result):
    return [rule["id"] for rule in result["rules"]]


def test_verified_country():
    result = get_eligibility_rules("Finland", "international_applicant_abroad")
    assert result["status"] == "success"
    assert result["tier"] == "verified"
    assert rule_ids(result) == ["fi-abroad-paid-internship", "fi-abroad-unpaid-short-internship"]
    assert "not legal advice" in result["disclaimer"]
    for rule in result["rules"]:
        assert rule["sources"], "every rule needs an official source"


def test_country_spelling():
    result = get_eligibility_rules("  the netherlands ", "local_student")
    assert result["country"] == "Netherlands"
    assert result["tier"] == "verified"


def test_live_country():
    result = get_eligibility_rules("Sweden", "international_applicant_abroad")
    assert result["tier"] == "live"
    assert result["rules"] == []
    assert result["official_link"].startswith("https://www.migrationsverket.se")


def test_eu_wide_rule():
    sweden = get_eligibility_rules("Sweden", "eu_eea_applicant")
    united_kingdom = get_eligibility_rules("UK", "eu_eea_applicant")
    assert sweden["tier"] == "verified"
    assert rule_ids(sweden) == ["eu-free-movement-work"]
    assert united_kingdom["tier"] == "live"


def test_unknown_country_and_category():
    unknown_country = get_eligibility_rules("Japan", "local_student")
    bad_category = get_eligibility_rules("Finland", "tourist")
    assert unknown_country["tier"] == "unclear"
    assert unknown_country["official_link"] is None
    assert bad_category["status"] == "error"
    assert "Use one of" in bad_category["error_message"]


if __name__ == "__main__":
    test_verified_country()
    test_country_spelling()
    test_live_country()
    test_eu_wide_rule()
    test_unknown_country_and_category()
    print("All eligibility tool checks passed.")

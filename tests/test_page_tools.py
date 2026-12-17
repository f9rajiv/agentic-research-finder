"""Checks for page_tools. Run with: python -m tests.test_page_tools

The first checks need no internet. The live examples at the end do.
"""

from research_discovery.tools.page_tools import extract_readable_text, fetch_page

SAMPLE_HTML = """
<html><head><title>Summer Programme</title><style>p {color: red}</style></head>
<body>
  <nav>Home | About | Contact</nav>
  <main><h1>Summer Programme 2027</h1>
  <p>Deadline for applications is   24 January 2027.</p>
  <script>trackVisitor()</script></main>
  <footer>Cookie settings</footer>
</body></html>
"""

# The site header holds menus. The header inside the article holds the deadline.
HEADER_HTML = """
<html><head><title>Job offer</title></head>
<body>
  <header><a>Home</a> <a>All jobs</a></header>
  <main><article>
    <header><h1>Summer Student Programme</h1><nav>Share</nav><div>Apply before 21/01/2027</div></header>
    <p>You will spend your summer in a research team with a supervisor and a project of your own.</p>
  </article></main>
</body></html>
"""

LIVE_EXAMPLES = [
    "https://www.astron.nl/education/summer-research-programme/",
    "https://www.aalto.fi/en/aalto-science-institute-asci/aalto-science-institute-international-summer-research-programme",
    "https://migri.fi/en/internship",
    "https://www.bamf.de/EN/Themen/MigrationAufenthalt/migrationaufenthalt-node.html",
    "https://france-visas.gouv.fr/en/web/france-visas/",
    "https://www.inclusion.gob.es/en/web/migraciones",
    "https://www.migrationsverket.se/en.html",
    "https://ind.nl/en",
]


def test_extract_keeps_content_and_drops_menus():
    page = extract_readable_text(SAMPLE_HTML)
    assert page["title"] == "Summer Programme"
    assert page["text"] == "Summer Programme 2027 Deadline for applications is 24 January 2027."


def test_extract_keeps_header_inside_main_content():
    text = extract_readable_text(HEADER_HTML)["text"]
    assert "Apply before 21/01/2027" in text
    assert text.startswith("Summer Student Programme")
    # The site header and the menu inside the article header are still dropped.
    assert "All jobs" not in text
    assert "Share" not in text


def test_bad_address_returns_error():
    result = fetch_page("ftp://example.org/file")
    assert result["status"] == "error"
    assert "http" in result["error_message"]


def test_unreachable_site_returns_error():
    result = fetch_page("https://this-site-does-not-exist.invalid/")
    assert result["status"] == "error"


def show_live_examples():
    for url in LIVE_EXAMPLES:
        result = fetch_page(url)
        if result["status"] == "success":
            detail = str(len(result["text"])) + " characters, truncated: " + str(result["truncated"])
        else:
            detail = result["error_message"]
        print(result["status"].upper().ljust(8), url[:60].ljust(60), detail)


if __name__ == "__main__":
    test_extract_keeps_content_and_drops_menus()
    test_extract_keeps_header_inside_main_content()
    test_bad_address_returns_error()
    test_unreachable_site_returns_error()
    print("All page tool checks passed.")
    show_live_examples()

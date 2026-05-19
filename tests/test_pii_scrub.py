from data.pipeline.pii_scrub import scrub


def test_email_and_phone():
    text = "Звяжыцеся са мной: ivan@example.com або +375 29 123 45 67."
    scrubbed, n = scrub(text)
    assert "<EMAIL>" in scrubbed
    assert "<PHONE>" in scrubbed
    assert n >= 2


def test_ip_and_card():
    text = "Адрас сервера 192.168.1.10, карта 4111 1111 1111 1111."
    scrubbed, n = scrub(text)
    assert "<IP>" in scrubbed
    assert "<CARD>" in scrubbed
    assert n >= 2


def test_keeps_cyrillic_intact():
    text = "Прывітанне свет"
    scrubbed, n = scrub(text)
    assert scrubbed == text
    assert n == 0

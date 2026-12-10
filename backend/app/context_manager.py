import re
from typing import Any

WORD_NUMBERS = {
    "one": 1,
    "single": 1,
    "a": 1,
    "first": 1,
    "final": 1,
    "last": 1,
    "two": 2,
    "second": 2,
    "three": 3,
    "third": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
    "six": 6,
    "sixth": 6,
    "seven": 7,
    "seventh": 7,
    "eight": 8,
    "eighth": 8,
    "nine": 9,
    "ninth": 9,
    "ten": 10,
    "tenth": 10,
}


def _parse_count(token: str) -> int | None:
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    return WORD_NUMBERS.get(t)


def _extract_effective_amount(clause: str) -> int | None:
    """
    Extract the effective monetary amount in a clause.
    If the clause is a correction ('changed from ₹3,500 to ₹3,200'), return the new ('to') amount.
    """
    to_match = re.search(r"\bto\s+(?:₹|rs\.?|inr)\s*(\d[\d,]*)", clause, re.IGNORECASE)
    if to_match:
        return int(to_match.group(1).replace(",", ""))
    matches = re.findall(r"(?:₹|rs\.?|inr)\s*(\d[\d,]*)", clause, re.IGNORECASE)
    if matches:
        return int(matches[-1].replace(",", ""))
    return None


def _extract_hotel_stays(message: str) -> list[dict[str, int]]:
    """
    Extract multi-tier grouped hotel night rates such as:
    'first two nights costing ₹2,400 per night and the final night costing ₹3,200'
    """
    stays: list[dict[str, int]] = []
    num_pat = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|first|final|last|single)"
    pattern = re.compile(
        rf"(?:first\s+|next\s+|remaining\s+|the\s+)?{num_pat}\s+nights?\s+(?:costing|at|for|was|were|@)?\s*(?:₹|rs\.?|inr)\s*(\d[\d,]*)",
        re.IGNORECASE,
    )
    for m in pattern.finditer(message):
        count = _parse_count(m.group(1))
        rate = int(m.group(2).replace(",", ""))
        if count and count > 0:
            stays.append({"nights": count, "rate": rate})
    return stays


def _extract_individual_hotel_nights(message: str) -> dict[str, int]:
    """
    Extract individual numbered hotel nights and single-night corrections:
    - 'Night 1: ₹2,200', 'Night 2: ₹2,800'
    - 'Third hotel night changed from ₹3,500 to ₹3,200'
    """
    updates: dict[str, int] = {}
    ord_pat = r"(\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|one|two|three|four|five|six|seven|eight|nine|ten)"

    for line in re.split(r"[\n.;]|,(?!\d)", message):
        m_a = re.search(rf"\bnight\s+{ord_pat}\b", line, re.IGNORECASE)
        if m_a:
            idx = _parse_count(m_a.group(1))
            amt = _extract_effective_amount(line)
            if idx and amt is not None:
                updates[str(idx)] = amt
            continue

        m_b = re.search(rf"\b{ord_pat}\s+(?:hotel\s+)?night\b", line, re.IGNORECASE)
        if m_b and "nights" not in line.lower():
            idx = _parse_count(m_b.group(1))
            amt = _extract_effective_amount(line)
            if idx and amt is not None:
                updates[str(idx)] = amt

    return updates


def _extract_meals_by_day(lines_with_section: list[tuple[str | None, str]]) -> dict[str, int]:
    """
    Extract day-range meal rates such as:
    'Days 1–2: ₹750/day' and 'Days 3–6: ₹950/day'
    """
    ranges: dict[str, int] = {}
    range_pat = re.compile(r"\bdays?\s+(\d+)\s*[\-–—to]+\s*(\d+)\b", re.IGNORECASE)
    for section, line in lines_with_section:
        if section != "meals" and not any(k in line.lower() for k in ("meal", "meals", "food")):
            continue
        m = range_pat.search(line)
        if m:
            amt = _extract_effective_amount(line)
            if amt is not None:
                key = f"{int(m.group(1))}-{int(m.group(2))}"
                ranges[key] = amt
    return ranges


def _extract_date_tag(clause: str) -> str | None:
    """
    Extract an expense date or trip-day tag from a transport clause, e.g.:
    'Day 1', 'on day 2', '2026-12-01', 'Dec 1', '12/01'.
    """
    m_day = re.search(r"\bday\s*(\d+)\b", clause, re.IGNORECASE)
    if m_day:
        return f"Day {int(m_day.group(1))}"
    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", clause)
    if m_iso:
        return m_iso.group(1)
    m_mon = re.search(
        r"\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)\b",
        clause,
        re.IGNORECASE,
    )
    if m_mon:
        return m_mon.group(1).title()
    return None


def _detect_section_header(line: str) -> str | None:
    clean = line.strip().rstrip(":").lower()
    if clean in ("hotel", "hotel accommodation", "accommodation"):
        return "hotel"
    if clean in ("meals", "meal", "food"):
        return "meals"
    if clean in ("transportation", "transport", "local transportation"):
        return "transport"
    if clean in ("documentation", "receipts", "invoices"):
        return "documentation"
    return None


def extract_facts_from_message(message: str, existing_facts: dict[str, Any]) -> dict[str, Any]:
    """
    Extract structured trip & expense facts from user text and merge with existing session facts.
    Preserves section headers across multiline inputs to avoid cross-category contamination.
    """
    facts = dict(existing_facts)
    text = message.lower()

    # Destination city
    dest_match = re.search(
        r"\b(?:to|in|at|visited|travelled to|traveled to|trip to)\s+([a-z]{3,})(?:\s+(?!(?:for|on|with|last|this|business|work|and|from|to|in)\b)([a-z]{3,}))?",
        message,
        re.IGNORECASE,
    )
    if dest_match:
        w1 = dest_match.group(1).strip()
        w2 = dest_match.group(2).strip() if dest_match.group(2) else ""
        candidate = f"{w1} {w2}".strip() if w2 else w1
        stop_words = {"the", "for", "hotel", "work", "client", "business", "office", "my", "our", "a", "an", "local", "all", "some"}
        if w1.lower() not in stop_words:
            facts["destination"] = candidate.title()

    # Trip days (supports '4 days', '4-day', 'Trip duration: 5 days', 'Days 3–6', '4 of 6 days')
    days_match = re.search(r"(?:trip\s+duration\s*[:\-]?\s*)?(\d+)[\s\-]+(?:day|days)\b", text)
    if days_match:
        facts["trip_days"] = int(days_match.group(1))

    # Infer max day from 'Days 3–6' or '4 of 6 days' if explicit trip_days wasn't found
    if "trip_days" not in facts:
        max_day = 0
        for m in re.finditer(r"\bdays?\s+\d+\s*[\-–—to]+\s*(\d+)\b", text):
            max_day = max(max_day, int(m.group(1)))
        for m in re.finditer(r"\b\d+\s*(?:of|out of|/)\s*(\d+)\s*days?\b", text):
            max_day = max(max_day, int(m.group(1)))
        if max_day > 0:
            facts["trip_days"] = max_day

    # Hotel nights
    nights_match = re.search(r"(\d+)[\s\-]+(?:night|nights)\b", text)
    if nights_match:
        facts["hotel_nights"] = int(nights_match.group(1))

    # Build section-annotated lines
    lines_with_section: list[tuple[str | None, str]] = []
    current_section: str | None = None
    for raw_line in message.splitlines():
        stripped = raw_line.strip().lstrip("-*• ").strip()
        if not stripped:
            continue
        hdr = _detect_section_header(stripped)
        if hdr:
            current_section = hdr
            continue
        lines_with_section.append((current_section, stripped))

    # 1. Individual hotel nights & single-night corrections
    night_updates = _extract_individual_hotel_nights(message)
    if night_updates:
        existing_rates = dict(facts.get("hotel_night_rates", {}))
        existing_rates.update(night_updates)
        facts["hotel_night_rates"] = existing_rates
        facts["hotel_nights"] = len(existing_rates)
        facts.pop("hotel_stays", None)
        facts.pop("hotel_claimed_per_night", None)
        facts.pop("hotel_claimed_total", None)

    # 2. Grouped multi-tier hotel stays
    stays = [] if night_updates else _extract_hotel_stays(message)
    if stays:
        facts["hotel_stays"] = stays
        facts.pop("hotel_night_rates", None)
        facts.pop("hotel_claimed_per_night", None)
        facts.pop("hotel_claimed_total", None)
        if "hotel_nights" not in facts:
            facts["hotel_nights"] = sum(s["nights"] for s in stays)

    # 3. Day-range meal rates ('Days 1–2: ₹750/day', 'Days 3–6: ₹950/day')
    meals_ranges = _extract_meals_by_day(lines_with_section)
    if meals_ranges:
        existing_meal_ranges = dict(facts.get("meals_by_day", {}))
        existing_meal_ranges.update(meals_ranges)
        facts["meals_by_day"] = existing_meal_ranges
        facts.pop("meals_claimed_per_day", None)
        facts.pop("meals_claimed_total", None)

    # 4. Process clauses within each section-annotated line
    for section, line_text in lines_with_section:
        for clause in re.split(r"[.;]|,(?!\d)|\band\b|\bbut\b", line_text.lower()):
            clause = clause.strip()
            if not clause:
                continue

            has_doc_word = ("receipt" in clause or "invoice" in clause)
            if has_doc_word and not re.search(r"₹|rs\.?|inr", clause):
                continue

            # Hotel claimed (skip if individual nights or grouped stays already matched)
            is_hotel = (section == "hotel") or any(k in clause for k in ("hotel", "room", "stay", "accommodation"))
            if not stays and not night_updates and is_hotel and not any(k in clause for k in ("airport", "cab", "transport", "meal")):
                is_per_night = bool(re.search(r"(?:/|per)\s*night", clause))
                val = _extract_effective_amount(clause)
                if val is not None:
                    if is_per_night:
                        facts["hotel_claimed_per_night"] = val
                        facts.pop("hotel_claimed_total", None)
                        facts.pop("hotel_stays", None)
                        facts.pop("hotel_night_rates", None)
                    else:
                        facts["hotel_claimed_total"] = val
                        facts.pop("hotel_claimed_per_night", None)
                        facts.pop("hotel_stays", None)
                        facts.pop("hotel_night_rates", None)
                continue

            # Meals claimed (skip if day-range meals matched on this line)
            is_meals = (section == "meals") or any(k in clause for k in ("meal", "meals", "food", "lunch", "dinner", "breakfast"))
            if not meals_ranges and is_meals:
                is_per_day = bool(re.search(r"(?:/|per|a)\s*day\b|\bdaily\b", clause))
                val = _extract_effective_amount(clause)
                if val is not None:
                    if is_per_day:
                        facts["meals_claimed_per_day"] = val
                        facts.pop("meals_claimed_total", None)
                        facts.pop("meals_by_day", None)
                    else:
                        facts["meals_claimed_total"] = val
                        facts.pop("meals_claimed_per_day", None)
                        facts.pop("meals_by_day", None)
                continue

            # Airport transfers
            if any(k in clause for k in ("airport transfer", "airport transfers", "airport cab", "airport taxi")):
                val = _extract_effective_amount(clause)
                if val is not None:
                    d_tag = _extract_date_tag(clause)
                    if d_tag:
                        items = list(facts.get("transport_items", []))
                        items.append({"category": "airport_transfer", "amount": val, "date": d_tag})
                        facts["transport_items"] = items
                    else:
                        facts["airport_transfer_claimed"] = val
                continue

            # Local transport claimed
            is_transport = (section == "transport") or any(k in clause for k in ("transport", "transportation", "cab", "taxi", "uber", "ola", "auto", "metro"))
            if is_transport:
                is_per_day = bool(re.search(r"(?:/|per|a)\s*day\b|\bdaily\b", clause))
                val = _extract_effective_amount(clause)
                if val is not None:
                    d_tag = _extract_date_tag(clause)
                    if d_tag and not is_per_day:
                        items = list(facts.get("transport_items", []))
                        items.append({"category": "local_cab", "amount": val, "date": d_tag})
                        facts["transport_items"] = items
                    elif is_per_day:
                        facts["transport_claimed_per_day"] = val
                        facts.pop("transport_claimed_total", None)
                    else:
                        facts["transport_claimed_total"] = val
                        facts.pop("transport_claimed_per_day", None)
                continue

            # Personal expenses
            if any(k in clause for k in ("personal", "shopping", "alcohol", "spa", "gift", "gifts", "entertainment")):
                val = _extract_effective_amount(clause)
                if val is not None:
                    facts["personal_claimed"] = val

    # Days since trip (submission timing)
    since_match = re.search(r"(?:submitted|submit|after|ago|passed)\s*(\d+)[\s\-]+days?", text)
    if since_match and ("ago" in text or "after" in text or "submit" in text):
        facts["days_since_trip"] = int(since_match.group(1))

    # 5. Granular per-category receipt/invoice extraction
    receipt_clauses = re.split(r"[.;\n]|,(?!\d)|\bbut\b", text)
    receipts_map = dict(facts.get("receipts", {}))
    for clause in receipt_clauses:
        c = clause.strip()
        if not c or ("receipt" not in c and "invoice" not in c):
            continue

        ratio_m = re.search(r"(\d+)\s*(?:of|out of|/)\s*(\d+)", c)
        is_missing = bool(re.search(r"\b(?:no|without|lost|missing|don't have|do not have)\b", c))
        is_present = bool(re.search(r"\b(?:all\s+available|available|have|got|with|attached)\b", c))

        matched_cat = False
        if "hotel" in c:
            if ratio_m:
                a, b = int(ratio_m.group(1)), int(ratio_m.group(2))
                receipts_map["hotel"] = "available" if a >= b else {"available_days": a, "total_days": b, "missing_days": b - a}
            else:
                receipts_map["hotel"] = "missing" if is_missing else "available"
            matched_cat = True
        if any(k in c for k in ("transport", "transportation", "cab", "airport")):
            if ratio_m:
                a, b = int(ratio_m.group(1)), int(ratio_m.group(2))
                receipts_map["transport"] = "available" if a >= b else {"available_days": a, "total_days": b, "missing_days": b - a}
            else:
                receipts_map["transport"] = "missing" if is_missing else "available"
            matched_cat = True
        if any(k in c for k in ("meal", "meals", "food")):
            if ratio_m:
                a, b = int(ratio_m.group(1)), int(ratio_m.group(2))
                receipts_map["meals"] = "available" if a >= b else {
                    "available_days": a,
                    "total_days": b,
                    "missing_days": b - a,
                }
            elif is_missing:
                cnt_m = re.search(r"(\d+|one|two|three|four|five)\s+(?:meal\s+)?receipts?", c)
                cnt = _parse_count(cnt_m.group(1)) if cnt_m else None
                receipts_map["meals"] = f"missing ({cnt} lost)" if cnt else "missing"
            else:
                receipts_map["meals"] = "available"
            matched_cat = True
        if not matched_cat:
            if is_missing:
                facts["has_receipts"] = False
            elif is_present:
                facts["has_receipts"] = True

    if receipts_map:
        facts["receipts"] = receipts_map
        has_any_issue = any(
            isinstance(v, dict) or "missing" in str(v) or "partial" in str(v)
            for v in receipts_map.values()
        )
        if has_any_issue:
            facts["has_receipts"] = False
        elif all(v == "available" for v in receipts_map.values()):
            facts["has_receipts"] = True

    return facts


def is_calculation_or_personalized_query(message: str, facts: dict[str, Any]) -> bool:
    text = message.lower()
    personal_signals = [
        "i travelled",
        "i traveled",
        "i stayed",
        "i spent",
        "my trip",
        "my expense",
        "my reimbursement",
        "calculate",
        "how much can i claim",
        "what is my eligible",
        "total eligible",
        "total claimed",
        "my hotel",
        "my meal",
        "my cab",
        "follow up",
        "what about",
        "also i",
        "changed from",
        "changed to",
        "trip duration",
        "night 1",
        "third hotel night",
        "local cab",
        "airport transfer",
    ]
    if any(sig in text for sig in personal_signals):
        return True
    if re.search(r"₹\s*\d+|\brs\.?\s*\d+|\b\d+[\s\-]+(?:days?|nights?)\b", text):
        return True
    if facts and len(text.split()) <= 12 and any(w in text for w in ("it", "that", "those", "total", "eligible", "hotel", "meals", "transport", "receipt")):
        return True
    return False


def build_context_messages(
    history: list[dict[str, Any]],
    facts: dict[str, Any],
    mode: str,
) -> tuple[list[dict[str, str]], int]:
    if mode == "baseline":
        selected = history[-10:]
        msgs = [{"role": m["role"], "content": m["content"]} for m in selected]
        chars = sum(len(m["content"]) for m in msgs)
        return msgs, chars

    msgs: list[dict[str, str]] = []
    if facts:
        fact_items = [f"{k}={v}" for k, v in facts.items() if v is not None]
        if fact_items:
            msgs.append(
                {
                    "role": "system",
                    "content": "Known employee trip facts from earlier turns: " + ", ".join(fact_items),
                }
            )
    recent = history[-4:]
    for m in recent:
        msgs.append({"role": m["role"], "content": m["content"]})
    chars = sum(len(m["content"]) for m in msgs)
    return msgs, chars

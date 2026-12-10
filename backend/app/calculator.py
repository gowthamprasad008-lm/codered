from typing import Any, Optional

from .config import (
    HOTEL_MAX_PER_NIGHT,
    MEALS_MAX_PER_DAY,
    SUBMISSION_DEADLINE_DAYS,
    TRANSPORT_MAX_PER_DAY,
)


def calculate_reimbursement(facts: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    Deterministically compute eligible reimbursement amounts from extracted trip/expense facts.
    Returns None if there are no numeric trip/expense facts to calculate.
    """
    trip_days = facts.get("trip_days")
    hotel_nights = facts.get("hotel_nights")
    hotel_night_rates = facts.get("hotel_night_rates")
    hotel_stays = facts.get("hotel_stays")
    hotel_claimed_per_night = facts.get("hotel_claimed_per_night")
    hotel_claimed_total = facts.get("hotel_claimed_total")
    meals_claimed_total = facts.get("meals_claimed_total")
    meals_claimed_per_day = facts.get("meals_claimed_per_day")
    meals_by_day = facts.get("meals_by_day")
    transport_claimed_total = facts.get("transport_claimed_total")
    transport_claimed_per_day = facts.get("transport_claimed_per_day")
    airport_transfer_claimed = facts.get("airport_transfer_claimed")
    transport_items = facts.get("transport_items") or []
    personal_claimed = facts.get("personal_claimed")
    days_since_trip = facts.get("days_since_trip")
    has_receipts = facts.get("has_receipts")
    receipts_map = facts.get("receipts", {})

    has_any_calc_input = any(
        v is not None
        for v in (
            trip_days,
            hotel_nights,
            hotel_night_rates,
            hotel_stays,
            hotel_claimed_per_night,
            hotel_claimed_total,
            meals_claimed_total,
            meals_claimed_per_day,
            meals_by_day,
            transport_claimed_total,
            transport_claimed_per_day,
            airport_transfer_claimed,
            transport_items or None,
            personal_claimed,
        )
    )
    if not has_any_calc_input:
        return None

    # Infer hotel nights from trip_days only if trip_days is known and hotel_nights is not
    if hotel_nights is None and hotel_night_rates:
        hotel_nights = len(hotel_night_rates)
    elif hotel_nights is None and hotel_stays:
        hotel_nights = sum(s["nights"] for s in hotel_stays)
    elif hotel_nights is None and trip_days is not None and trip_days > 1:
        hotel_nights = trip_days - 1
    elif hotel_nights is None and trip_days == 1:
        hotel_nights = 0

    breakdown: list[dict[str, Any]] = []
    special_approval_reasons: list[str] = []
    conditional_special_approval_reasons: list[str] = []
    documentation_issues: list[str] = []
    missing_info: list[str] = []
    total_eligible = 0
    total_claimed = 0
    special_approval_amount = 0
    is_estimate_only = False

    # 1. Hotel accommodation
    if hotel_night_rates:
        ordered_keys = sorted(hotel_night_rates.keys(), key=lambda k: int(k))
        claimed = sum(hotel_night_rates[k] for k in ordered_keys)
        eligible = sum(min(hotel_night_rates[k], HOTEL_MAX_PER_NIGHT) for k in ordered_keys)
        nights_count = len(ordered_keys)
        exceeds = any(hotel_night_rates[k] > HOTEL_MAX_PER_NIGHT for k in ordered_keys)
        excess_amt = claimed - eligible
        total_claimed += claimed
        total_eligible += eligible
        if exceeds:
            special_approval_amount += excess_amt
            over_nights = [
                f"Night {k} (₹{hotel_night_rates[k]:,})"
                for k in ordered_keys
                if hotel_night_rates[k] > HOTEL_MAX_PER_NIGHT
            ]
            special_approval_reasons.append(
                f"Hotel rate for {', '.join(over_nights)} exceeds the ₹{HOTEL_MAX_PER_NIGHT:,}/night policy limit by ₹{excess_amt:,}."
            )
        tier_desc = ", ".join(f"N{k}: ₹{hotel_night_rates[k]:,}" for k in ordered_keys)
        breakdown.append(
            {
                "category": "Hotel Accommodation",
                "nights_or_days": f"{nights_count} night(s) ({tier_desc})",
                "policy_limit": f"₹{HOTEL_MAX_PER_NIGHT:,}/night (max ₹{nights_count * HOTEL_MAX_PER_NIGHT:,})",
                "claimed": claimed,
                "eligible": eligible,
                "exceeds_limit": exceeds,
            }
        )
    elif hotel_stays:
        claimed = sum(s["nights"] * s["rate"] for s in hotel_stays)
        eligible = sum(s["nights"] * min(s["rate"], HOTEL_MAX_PER_NIGHT) for s in hotel_stays)
        nights_count = sum(s["nights"] for s in hotel_stays)
        exceeds = any(s["rate"] > HOTEL_MAX_PER_NIGHT for s in hotel_stays)
        excess_amt = claimed - eligible
        total_claimed += claimed
        total_eligible += eligible
        if exceeds:
            special_approval_amount += excess_amt
            over_tiers = [
                f"{s['nights']} night(s) at ₹{s['rate']:,}/night"
                for s in hotel_stays
                if s["rate"] > HOTEL_MAX_PER_NIGHT
            ]
            special_approval_reasons.append(
                f"Hotel rate ({', '.join(over_tiers)}) exceeds the ₹{HOTEL_MAX_PER_NIGHT:,}/night policy limit by ₹{excess_amt:,}."
            )
        tier_desc = " + ".join(f"{s['nights']}n×₹{s['rate']:,}" for s in hotel_stays)
        breakdown.append(
            {
                "category": "Hotel Accommodation",
                "nights_or_days": f"{nights_count} night(s) ({tier_desc})",
                "policy_limit": f"₹{HOTEL_MAX_PER_NIGHT:,}/night (max ₹{nights_count * HOTEL_MAX_PER_NIGHT:,})",
                "claimed": claimed,
                "eligible": eligible,
                "exceeds_limit": exceeds,
            }
        )
    elif hotel_nights is not None and hotel_nights > 0:
        max_hotel = hotel_nights * HOTEL_MAX_PER_NIGHT
        if hotel_claimed_total is not None:
            claimed = int(hotel_claimed_total)
            per_night = claimed / hotel_nights
            eligible = min(claimed, max_hotel)
            total_claimed += claimed
            total_eligible += eligible
            exceeds = per_night > HOTEL_MAX_PER_NIGHT
            if exceeds:
                excess_amt = claimed - eligible
                special_approval_amount += excess_amt
                special_approval_reasons.append(
                    f"Hotel expense (₹{per_night:,.0f}/night, total ₹{claimed:,}) exceeds the ₹{HOTEL_MAX_PER_NIGHT:,}/night policy limit by ₹{excess_amt:,}."
                )
            breakdown.append(
                {
                    "category": "Hotel Accommodation",
                    "nights_or_days": f"{hotel_nights} night(s)",
                    "policy_limit": f"₹{HOTEL_MAX_PER_NIGHT:,}/night (max ₹{max_hotel:,})",
                    "claimed": claimed,
                    "eligible": eligible,
                    "exceeds_limit": exceeds,
                }
            )
        elif hotel_claimed_per_night is not None:
            claimed = int(hotel_claimed_per_night) * hotel_nights
            eligible = min(claimed, max_hotel)
            total_claimed += claimed
            total_eligible += eligible
            exceeds = hotel_claimed_per_night > HOTEL_MAX_PER_NIGHT
            if exceeds:
                excess_amt = claimed - eligible
                special_approval_amount += excess_amt
                special_approval_reasons.append(
                    f"Hotel rate (₹{hotel_claimed_per_night:,}/night) exceeds the ₹{HOTEL_MAX_PER_NIGHT:,}/night policy limit by ₹{excess_amt:,}."
                )
            breakdown.append(
                {
                    "category": "Hotel Accommodation",
                    "nights_or_days": f"{hotel_nights} night(s)",
                    "policy_limit": f"₹{HOTEL_MAX_PER_NIGHT:,}/night (max ₹{max_hotel:,})",
                    "claimed": claimed,
                    "eligible": eligible,
                    "exceeds_limit": exceeds,
                }
            )
        else:
            is_estimate_only = True
            breakdown.append(
                {
                    "category": "Hotel Accommodation (Max Eligible)",
                    "nights_or_days": f"{hotel_nights} night(s)",
                    "policy_limit": f"₹{HOTEL_MAX_PER_NIGHT:,}/night",
                    "claimed": None,
                    "eligible": max_hotel,
                    "exceeds_limit": False,
                }
            )
            total_eligible += max_hotel
            missing_info.append("actual hotel bill amount")

    # 2. Meals (never invent 1 day when trip_days is unknown)
    if meals_by_day:
        claimed = 0
        eligible = 0
        total_meal_days = 0
        range_parts: list[str] = []
        excess_parts: list[str] = []
        for rng, rate in sorted(meals_by_day.items(), key=lambda kv: int(kv[0].split("-")[0])):
            a, b = [int(x) for x in rng.split("-")]
            d_cnt = b - a + 1
            total_meal_days += d_cnt
            c_part = d_cnt * rate
            e_part = d_cnt * min(rate, MEALS_MAX_PER_DAY)
            claimed += c_part
            eligible += e_part
            range_parts.append(f"Days {rng}: {d_cnt}d×₹{rate:,}")
            if rate > MEALS_MAX_PER_DAY:
                excess_parts.append(f"Days {rng} (₹{rate:,}/day, excess ₹{c_part - e_part:,})")
        total_claimed += claimed
        total_eligible += eligible
        exceeds = claimed > eligible
        if exceeds:
            excess_amt = claimed - eligible
            special_approval_amount += excess_amt
            special_approval_reasons.append(
                f"Meals ({', '.join(excess_parts)}) exceed the ₹{MEALS_MAX_PER_DAY:,}/day limit (unused daily limits cannot be carried forward per POL-MEA-002 §2.1)."
            )
        days_label = f"{trip_days or total_meal_days} day(s)"
        breakdown.append(
            {
                "category": "Meals",
                "nights_or_days": f"{days_label} ({', '.join(range_parts)})",
                "policy_limit": f"₹{MEALS_MAX_PER_DAY:,}/day (no carry-forward; 6-day max ₹{total_meal_days * MEALS_MAX_PER_DAY:,})"
                if total_meal_days == 6
                else f"₹{MEALS_MAX_PER_DAY:,}/day (max ₹{(trip_days or total_meal_days) * MEALS_MAX_PER_DAY:,})",
                "claimed": claimed,
                "eligible": eligible,
                "exceeds_limit": exceeds,
            }
        )
    elif meals_claimed_total is not None or meals_claimed_per_day is not None or trip_days is not None:
        if trip_days is not None:
            max_meals = trip_days * MEALS_MAX_PER_DAY
            if meals_claimed_total is not None:
                claimed = int(meals_claimed_total)
                eligible = min(claimed, max_meals)
                total_claimed += claimed
                total_eligible += eligible
                exceeds = claimed > max_meals
                if exceeds:
                    excess_amt = claimed - eligible
                    special_approval_amount += excess_amt
                    special_approval_reasons.append(
                        f"Meals expense (₹{claimed:,}) exceeds the ₹{MEALS_MAX_PER_DAY:,}/day limit (max ₹{max_meals:,} for {trip_days} day(s)) by ₹{excess_amt:,}."
                    )
                breakdown.append(
                    {
                        "category": "Meals",
                        "nights_or_days": f"{trip_days} day(s)",
                        "policy_limit": f"₹{MEALS_MAX_PER_DAY:,}/day (max ₹{max_meals:,})",
                        "claimed": claimed,
                        "eligible": eligible,
                        "exceeds_limit": exceeds,
                    }
                )
            elif meals_claimed_per_day is not None:
                claimed = int(meals_claimed_per_day) * trip_days
                eligible = min(claimed, max_meals)
                total_claimed += claimed
                total_eligible += eligible
                exceeds = meals_claimed_per_day > MEALS_MAX_PER_DAY
                if exceeds:
                    excess_amt = claimed - eligible
                    special_approval_amount += excess_amt
                    special_approval_reasons.append(
                        f"Daily meals (₹{meals_claimed_per_day:,}/day, total ₹{claimed:,}) exceed the ₹{MEALS_MAX_PER_DAY:,}/day policy limit by ₹{excess_amt:,}."
                    )
                breakdown.append(
                    {
                        "category": "Meals",
                        "nights_or_days": f"{trip_days} day(s)",
                        "policy_limit": f"₹{MEALS_MAX_PER_DAY:,}/day (max ₹{max_meals:,})",
                        "claimed": claimed,
                        "eligible": eligible,
                        "exceeds_limit": exceeds,
                    }
                )
            else:
                is_estimate_only = True
                breakdown.append(
                    {
                        "category": "Meals (Max Eligible)",
                        "nights_or_days": f"{trip_days} day(s)",
                        "policy_limit": f"₹{MEALS_MAX_PER_DAY:,}/day",
                        "claimed": None,
                        "eligible": max_meals,
                        "exceeds_limit": False,
                    }
                )
                total_eligible += max_meals
                missing_info.append("actual meal expenses")
        else:
            # trip_days is unknown: do NOT default to 1 day
            if meals_claimed_total is not None:
                claimed = int(meals_claimed_total)
                total_claimed += claimed
                breakdown.append(
                    {
                        "category": "Meals",
                        "nights_or_days": "Duration unknown",
                        "policy_limit": f"₹{MEALS_MAX_PER_DAY:,}/day",
                        "claimed": claimed,
                        "eligible": None,
                        "exceeds_limit": False,
                    }
                )
            missing_info.append("trip duration (number of days) to compute meal cap")

    # 3. Local transportation & Airport transfers (POL-TRN-003 §3.1 & §3.2: combined ₹1,000/day cap)
    has_transport_input = (
        transport_claimed_total is not None
        or transport_claimed_per_day is not None
        or airport_transfer_claimed is not None
        or len(transport_items) > 0
        or trip_days is not None
    )
    if has_transport_input:
        local_undated = int(transport_claimed_total) if transport_claimed_total is not None else 0
        airport_undated = int(airport_transfer_claimed) if airport_transfer_claimed is not None else 0
        undated_combined = local_undated + airport_undated

        if transport_items and undated_combined == 0 and transport_claimed_per_day is None:
            # Aggregate dated local cab + airport transfer expenses by date
            by_date: dict[str, list[dict[str, Any]]] = {}
            for item in transport_items:
                d_key = item["date"]
                by_date.setdefault(d_key, []).append(item)

            dated_claimed = 0
            dated_eligible = 0
            dated_excess = 0
            date_summaries: list[str] = []
            excess_dates: list[str] = []
            for d_key, items_list in by_date.items():
                d_sum = sum(i["amount"] for i in items_list)
                d_elig = min(d_sum, TRANSPORT_MAX_PER_DAY)
                d_exc = max(0, d_sum - TRANSPORT_MAX_PER_DAY)
                dated_claimed += d_sum
                dated_eligible += d_elig
                dated_excess += d_exc
                date_summaries.append(f"{d_key}: ₹{d_sum:,} (elig ₹{d_elig:,})")
                if d_exc > 0:
                    excess_dates.append(f"{d_key} (₹{d_sum:,}, excess ₹{d_exc:,})")

            total_claimed += dated_claimed
            total_eligible += dated_eligible
            exceeds = dated_excess > 0
            if exceeds:
                special_approval_amount += dated_excess
                special_approval_reasons.append(
                    f"Combined transport on {', '.join(excess_dates)} exceeds the ₹{TRANSPORT_MAX_PER_DAY:,}/day limit (POL-TRN-003 §3.2)."
                )
            breakdown.append(
                {
                    "category": "Local Transportation & Airport Transfers (Combined by Date, POL-TRN-003 §3.2)",
                    "nights_or_days": f"{len(by_date)} dated day(s) ({'; '.join(date_summaries)})",
                    "policy_limit": f"₹{TRANSPORT_MAX_PER_DAY:,}/day combined",
                    "claimed": dated_claimed,
                    "eligible": dated_eligible,
                    "exceeds_limit": exceeds,
                }
            )
        elif transport_claimed_per_day is not None and trip_days is not None and airport_undated == 0 and not transport_items:
            claimed = int(transport_claimed_per_day) * trip_days
            max_transport = trip_days * TRANSPORT_MAX_PER_DAY
            eligible = min(claimed, max_transport)
            total_claimed += claimed
            total_eligible += eligible
            exceeds = transport_claimed_per_day > TRANSPORT_MAX_PER_DAY
            if exceeds:
                excess_amt = claimed - eligible
                special_approval_amount += excess_amt
                special_approval_reasons.append(
                    f"Daily local transportation (₹{transport_claimed_per_day:,}/day) exceeds the ₹{TRANSPORT_MAX_PER_DAY:,}/day limit by ₹{excess_amt:,}."
                )
            breakdown.append(
                {
                    "category": "Local Transportation",
                    "nights_or_days": f"{trip_days} day(s)",
                    "policy_limit": f"₹{TRANSPORT_MAX_PER_DAY:,}/day combined (max ₹{max_transport:,})",
                    "claimed": claimed,
                    "eligible": eligible,
                    "exceeds_limit": exceeds,
                }
            )
        elif undated_combined > 0 or transport_items:
            dated_claimed = sum(i["amount"] for i in transport_items)
            combined_claimed = undated_combined + dated_claimed
            total_claimed += combined_claimed

            # Only confirm eligibility without dates if total <= single-day ₹1,000 cap
            if combined_claimed <= TRANSPORT_MAX_PER_DAY:
                total_eligible += combined_claimed
                breakdown.append(
                    {
                        "category": "Local Transportation & Airport Transfers (Combined, POL-TRN-003 §3.2)"
                        if airport_undated > 0
                        else "Local Transportation",
                        "nights_or_days": f"{trip_days} day(s)" if trip_days else "Duration unknown",
                        "policy_limit": f"₹{TRANSPORT_MAX_PER_DAY:,}/day combined"
                        + (f" (max ₹{trip_days * TRANSPORT_MAX_PER_DAY:,})" if trip_days else ""),
                        "claimed": combined_claimed,
                        "eligible": combined_claimed,
                        "exceeds_limit": False,
                    }
                )
            else:
                # Combined > ₹1,000 without complete dates: mark pending, do NOT assume eligibility or invent excess
                parts_desc = []
                if local_undated > 0:
                    parts_desc.append(f"local cab ₹{local_undated:,}")
                if airport_undated > 0:
                    parts_desc.append(f"airport transfers ₹{airport_undated:,}")
                if dated_claimed > 0:
                    parts_desc.append(f"dated items ₹{dated_claimed:,}")
                conditional_special_approval_reasons.append(
                    f"Combined local transportation & airport transfers ({', '.join(parts_desc)}; total ₹{combined_claimed:,}) exceed ₹{TRANSPORT_MAX_PER_DAY:,} and require expense dates to verify daily compliance under POL-TRN-003 §3.2."
                )
                missing_info.append("expense date(s) for local transportation and airport transfers")
                breakdown.append(
                    {
                        "category": "Local Transportation & Airport Transfers (Combined, POL-TRN-003 §3.2)",
                        "nights_or_days": f"Pending expense dates ({', '.join(parts_desc)})",
                        "policy_limit": f"₹{TRANSPORT_MAX_PER_DAY:,}/day combined",
                        "claimed": combined_claimed,
                        "eligible": None,
                        "exceeds_limit": False,
                        "pending_dates": True,
                    }
                )
        elif trip_days is not None:
            is_estimate_only = True
            max_transport = trip_days * TRANSPORT_MAX_PER_DAY
            breakdown.append(
                {
                    "category": "Local Transportation (Max Eligible)",
                    "nights_or_days": f"{trip_days} day(s)",
                    "policy_limit": f"₹{TRANSPORT_MAX_PER_DAY:,}/day",
                    "claimed": None,
                    "eligible": max_transport,
                    "exceeds_limit": False,
                }
            )
            total_eligible += max_transport
            missing_info.append("actual local transportation expenses")

    # 4. Personal expenses (always 0 eligible)
    if personal_claimed is not None and personal_claimed > 0:
        total_claimed += int(personal_claimed)
        breakdown.append(
            {
                "category": "Personal Expenses",
                "nights_or_days": "-",
                "policy_limit": "Not reimbursable (₹0)",
                "claimed": int(personal_claimed),
                "eligible": 0,
                "exceeds_limit": True,
            }
        )

    # 5. Deadline & granular receipt checks
    if days_since_trip is not None and days_since_trip > SUBMISSION_DEADLINE_DAYS:
        special_approval_reasons.append(
            f"Submission is {days_since_trip} days after the trip, exceeding the {SUBMISSION_DEADLINE_DAYS}-day deadline."
        )

    if receipts_map:
        for cat, status in receipts_map.items():
            if isinstance(status, dict):
                avail = status.get("available_days", 0)
                total_d = status.get("total_days", 0)
                miss_d = status.get("missing_days", max(0, total_d - avail))
                documentation_issues.append(
                    f"{cat.title()} receipts: {avail} of {total_d} days available ({miss_d} day(s) missing) — POL-SUB-004 Section 4.2 requires itemized receipts for all claims."
                )
            elif "missing" in str(status):
                documentation_issues.append(
                    f"{cat.title()} receipts: {status} — POL-SUB-004 Section 4.2 requires itemized receipts for all claims; missing-receipt items cannot be approved without Finance documentation."
                )
    elif has_receipts is False:
        documentation_issues.append(
            "Receipts are missing; POL-SUB-004 Section 4.2 requires valid receipts for all claims."
        )
    elif has_receipts is None:
        missing_info.append("confirmation that you have itemized receipts")

    return {
        "breakdown": breakdown,
        "total_claimed": total_claimed if total_claimed > 0 else None,
        "total_eligible": total_eligible,
        "special_approval_amount": special_approval_amount,
        "is_estimate_only": is_estimate_only,
        "requires_special_approval": len(special_approval_reasons) > 0,
        "special_approval_reasons": special_approval_reasons,
        "conditional_special_approval_reasons": conditional_special_approval_reasons,
        "has_pending_transport": any(b.get("pending_dates") for b in breakdown),
        "documentation_issues": documentation_issues,
        "missing_info": missing_info,
    }


def format_authoritative_breakdown(calc: dict[str, Any]) -> str:
    """
    Generate the exact, authoritative reimbursement summary and breakdown directly from Python calculator output.
    """
    total_claimed_str = f"₹{calc['total_claimed']:,}" if calc["total_claimed"] is not None else "Not provided"
    approval_text = "Yes" if calc["requires_special_approval"] else "No"
    pending_note = " (excluding pending transport items awaiting expense dates)" if calc.get("has_pending_transport") else ""
    intro = (
        f"Based on TechNova reimbursement policy, your **Total Claimed** is {total_claimed_str} "
        f"and your confirmed **Total Eligible** reimbursement is **₹{calc['total_eligible']:,}**{pending_note} "
        f"(Confirmed Special Approval Required: **{approval_text}**)."
    )
    lines = [intro, "", "**Reimbursement Breakdown (Policy Calculator):**"]
    for item in calc["breakdown"]:
        claimed_str = f"₹{item['claimed']:,}" if item["claimed"] is not None else "Not provided"
        if item.get("pending_dates"):
            eligible_str = "Pending (expense dates required)"
        elif item["eligible"] is not None:
            eligible_str = f"**₹{item['eligible']:,}**"
        else:
            eligible_str = "Requires HR/duration clarification"
        status_note = " (Exceeds limit)" if item["exceeds_limit"] else ""
        lines.append(
            f"- **{item['category']}** ({item['nights_or_days']}): Limit {item['policy_limit']} | Claimed: {claimed_str} | Eligible: {eligible_str}{status_note}"
        )

    lines.append(f"- **Total Claimed:** {total_claimed_str}")
    lines.append(
        f"- **Confirmed Total Eligible:** **₹{calc['total_eligible']:,}**"
        + (" (includes max policy estimates for unprovided items)" if calc["is_estimate_only"] else "")
    )

    if calc["requires_special_approval"]:
        amt_note = (
            f" (₹{calc['special_approval_amount']:,} confirmed excess over standard caps)"
            if calc.get("special_approval_amount", 0) > 0
            else ""
        )
        lines.append(f"- **Special Approval Required (Confirmed Excess):** **Yes**{amt_note}")
        for reason in calc["special_approval_reasons"]:
            lines.append(f"  - {reason}")
    else:
        lines.append("- **Special Approval Required (Confirmed Excess):** **No**")

    if calc.get("conditional_special_approval_reasons"):
        lines.append("- **Conditional / Pending Verification (Dates Needed):**")
        for cond in calc["conditional_special_approval_reasons"]:
            lines.append(f"  - {cond}")

    if calc.get("documentation_issues"):
        lines.append("- **Additional Documentation Required:**")
        for doc in calc["documentation_issues"]:
            lines.append(f"  - {doc}")

    if calc["missing_info"]:
        lines.append(f"- **Missing Information Needed:** {', '.join(calc['missing_info'])}")

    return "\n".join(lines)


def format_calculation_for_prompt(calc: dict[str, Any]) -> str:
    lines = ["DETERMINISTIC REIMBURSEMENT CALCULATION (use these exact figures):"]
    for item in calc["breakdown"]:
        claimed_str = (
            f"₹{item['claimed']:,}"
            if item["claimed"] is not None
            else "NOT PROVIDED (do not invent a claimed amount; ask the employee)"
        )
        elig_str = f"₹{item['eligible']:,}" if item["eligible"] is not None else "Requires clarification"
        lines.append(
            f"- {item['category']} ({item['nights_or_days']}): Limit {item['policy_limit']} | Claimed: {claimed_str} | Eligible: {elig_str}"
        )
    lines.append(f"- Total Eligible Amount: ₹{calc['total_eligible']:,}")
    if calc["total_claimed"] is not None:
        lines.append(f"- Total Claimed Amount: ₹{calc['total_claimed']:,}")
    if calc["requires_special_approval"]:
        lines.append("- Special Approval Required: YES")
        for r in calc["special_approval_reasons"]:
            lines.append(f"  * {r}")
    if calc.get("documentation_issues"):
        lines.append("- Documentation Issues:")
        for d in calc["documentation_issues"]:
            lines.append(f"  * {d}")
    if calc["missing_info"]:
        lines.append(f"- Missing Information to Clarify: {', '.join(calc['missing_info'])}")
    return "\n".join(lines)

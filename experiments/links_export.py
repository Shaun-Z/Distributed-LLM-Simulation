"""Write experiments/results/links.json, the link table of the workbench, from link_sources.json.

uv run python experiments/links_export.py
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
GROUPS = {
    "wifi": "Wi-Fi",
    "ethernet": "Ethernet",
    "usb": "USB",
    "thunderbolt": "Thunderbolt",
    "card": "Network cards",
    "internet": "Internet",
    "reference": "Earlier studies",
}
PROGRAMS = {
    "llama.cpp": "llama.cpp",
    "mlx": "MLX",
    "what_if": "A program like MLX (does not exist for these computers)",
}


def figure(value, unit, accessed, sources):
    dates = sorted({d for key in value["sources"] if (d := sources[key]["date"])})
    out = {
        "value": value["main"],
        "low": value["low"],
        "high": value["high"],
        "unit": unit,
        "basis": value["basis"],
        "sources": value["sources"],
        "date": ", ".join(dates) or f"read {accessed}",
    }
    if "note" in value:
        out["note"] = value["note"]
    elif value["basis"] == "assumed":
        out["note"] = "Our choice, not a measurement."
    return out


def unknown(unit, note):
    return {"value": None, "unit": unit, "note": note}


def delays(catalogue, entry):
    """What each program adds on this link; a figure with the wire in it is the whole delay."""
    out = []
    for row in catalogue["software_delay"]:
        if entry["id"] in row["links"]:
            out.append(
                {"program": PROGRAMS[row["program"]], "machines": row["machines"]}
                | figure(row["software_delay_s"], "s", catalogue["accessed"], catalogue["sources"])
                | {"includes_wire": row["includes_wire_delay"]}
            )
    return out


def measured_only_together(catalogue, entry):
    """Links whose one delay was measured with a program, so no delay of the bare link exists."""
    return any(
        row["includes_wire_delay"] and row["measured_on"] == entry["id"]
        for row in catalogue["software_delay"]
    )


def export(catalogue):
    accessed, sources = catalogue["accessed"], catalogue["sources"]
    links = []
    for entry in sorted(catalogue["links"], key=lambda e: e["rate_send_Bps"]["main"]):
        units = (("wire_delay_s", "s"), ("rate_send_Bps", "B/s"), ("rate_receive_Bps", "B/s"))
        values = {
            key: figure(entry[key], unit, accessed, sources)
            if entry["usable"]
            else unknown(unit, entry["note"])
            for key, unit in units
        }
        values["software_delay_s"] = delays(catalogue, entry)
        if measured_only_together(catalogue, entry):
            # one measurement, shown once: with the program's figure
            values["wire_delay_s"] = unknown(
                "s",
                "Not measured without a program: the figure with MLX below is the whole delay.",
            )
        spread = entry["delay_spread"]
        for key in ("duplex", "medium", "copies", "most_computers"):
            values[key] = {"value": entry[key]} | entry["origins"][key]
        values["delay_spread"] = {
            "value": {
                "law": "log-normal, one draw for each message",
                "median": spread["median_s"],
                "p99": spread["p99_s"],
                "unit": "s",
            }
            if spread
            else None
        } | entry["origins"]["delay_spread"]
        if values["most_computers"]["value"] is None:
            values["most_computers"]["note"] = "No limit set in the earlier studies."
        links.append(
            {
                "key": entry["id"],
                "name": entry["name"],
                "short_name": entry["short_name"],
                "group": GROUPS[entry["family"]],
                "note": " ".join(filter(None, [f"Needs: {entry['needs']}", entry.get("note")])),
                "values": values,
            }
        )
    cited = set()
    for link in links:
        for value in link["values"].values():
            for item in value if isinstance(value, list) else [value]:
                cited.update(item.get("sources", []))
    return {
        "schema_version": 1,
        "accessed": accessed,
        "sources": {
            key: {
                "title": sources[key]["title"],
                "url": sources[key]["url"],
                "note": sources[key]["date"],
            }
            for key in sources
            if key in cited
        },
        "links": links,
    }


def main():
    catalogue = json.loads((HERE / "link_sources.json").read_text())
    target = HERE / "results" / "links.json"
    target.write_text(json.dumps(export(catalogue), indent=1, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()

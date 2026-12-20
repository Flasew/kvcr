# SPDX-License-Identifier: Apache-2.0
"""Draw the two TTFT clocks on a common axis using the same requests in each bar."""

from xml.sax.saxutils import escape

from check import D, breakdown, load


def chart():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="603" viewBox="0 0 1160 603" role="img">',
        "<title>First-token time since dependency release, including and excluding client queueing</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    ink = "#142d3e"
    muted = "#486274"
    colors = ["#dbe5ec", "#975027", "#126e72"]

    def text(x, y, s, size=15, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def box(x, y, w, h, c):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>'
        )

    text(22, 36, "Where did the first-token time go?", 25, weight=700)
    text(
        22,
        65,
        "Each bar starts when the request is ready. Send TTFT starts at the end of the gray segment.",
        17,
        muted,
    )
    for x, c, s in zip(
        (22, 232, 487),
        colors,
        (
            "Wait for client slot",
            "Worker admission queue",
            "After admission + other time",
        ),
        strict=True,
    ):
        box(x, 85, 16, 16, c)
        text(x + 23, 99, s)
    start, unit = 145, 80
    for i in range(11):
        x = start + i * unit
        text(x, 133, f"{i} s", 13, muted, anchor="middle")
        box(x, 170, 1, 361, "#e8edf0")
    text(1010, 133, "Send", 15, weight=700, anchor="end")
    text(1128, 133, "Ready", 15, weight=700, anchor="end")
    titles = [
        "Same 30 long prompts without dependencies, averaged across replays",
        "Request at send p99 in each replay, averaged across replays",
        "One matched example in pair 07, the same 16,320-token prompt on both stacks",
    ]
    for i, (_, arms) in enumerate(breakdown(load())):
        top = 172 + i * 128
        box(17, top - 26, 1124, 29, "#f3f6f8")
        text(24, top - 6, titles[i], 16, weight=600)
        for j, (label, a) in enumerate(zip(("Guard", "Mooncake"), arms, strict=True)):
            y = top + 11 + j * 40
            text(23, y + 21, label, 16, weight=600)
            x = start
            assert a["ready_ms"] <= 10000
            for k, ms in enumerate(
                (a["slot_ms"], a["wait_ms"], a["service_ms"] + a["other_ms"])
            ):
                w = unit * ms / 1000
                box(x, y, w, 30, colors[k])
                if w >= 41:
                    text(
                        x + w / 2,
                        y + 20,
                        f"{ms / 1000:.2f}",
                        14,
                        ink if k == 0 else "#ffffff",
                        600,
                        "middle",
                    )
                x += w
            for xx, metric in ((1010, "send_ms"), (1128, "ready_ms")):
                text(
                    xx,
                    y + 21,
                    f"{a[metric] / 1000:.3f} s",
                    16,
                    weight=600,
                    anchor="end",
                )
    text(
        22,
        559,
        "The request at send p99 can differ across stacks. Its ready time is for that request and can differ from ready p99.",
        15,
        muted,
    )
    text(
        22,
        584,
        "All times in seconds. Cold prefill reference across two TP4 replicas is 57,171 fresh positions/s.",
        15,
        muted,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (D / "latency.svg").write_text(chart())

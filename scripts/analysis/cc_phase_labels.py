"""Phase-semantic groups for the contact-context gate (design v4 §6.2), first version for review.

A phase is the stretch of an arm's motion before its next gripper event; its label comes from the task semantics and the
event type (C = gripper closes, O = gripper opens). Which fields each group receives is NOT decided here: it is measured
(offline information value, then validation rollouts). This file only defines the groups.

  python scripts/analysis/cc_phase_labels.py --out $FMOT_DATA/cc_phase_labels.json --md docs/cc_phase_labels.md
"""

import argparse
import json

GROUPS = {
    "grasp_pick": "close on a free object that will be carried (pick)",
    "grasp_hold": "close on a tool / handle / articulated part that is used while held (no release in the task)",
    "press": "close, then press with the closed gripper (button, stapler)",
    "place_target": "open to set the object on a target region (pad, plate, scale, stand, mat)",
    "place_precise": "open where geometry is tight: stacking, ordering, hanging",
    "place_into": "open to drop / put the object into a container (basket, bin, box, cabinet)",
    "handover": "close or open as part of a hand-to-hand transfer",
}
# task -> label of its close events, label of its open events
TASKS = {
    "adjust_bottle": ("grasp_hold", None), "beat_block_hammer": ("grasp_hold", None),
    "blocks_ranking_rgb": ("grasp_pick", "place_precise"), "blocks_ranking_size": ("grasp_pick", "place_precise"),
    "click_alarmclock": ("press", None), "click_bell": ("press", None),
    "dump_bin_bigbin": ("grasp_hold", "place_target"), "grab_roller": ("grasp_hold", None),
    "handover_block": ("handover", "handover"), "handover_mic": ("handover", "handover"),
    "hanging_mug": ("grasp_pick", "place_precise"), "lift_pot": ("grasp_hold", None),
    "move_can_pot": ("grasp_pick", "place_target"), "move_pillbottle_pad": ("grasp_pick", "place_target"),
    "move_playingcard_away": ("grasp_pick", "place_target"), "move_stapler_pad": ("grasp_pick", "place_target"),
    "open_laptop": ("grasp_hold", None), "open_microwave": ("grasp_hold", None),
    "pick_diverse_bottles": ("grasp_pick", None), "pick_dual_bottles": ("grasp_pick", None),
    "place_a2b_left": ("grasp_pick", "place_target"), "place_a2b_right": ("grasp_pick", "place_target"),
    "place_bread_basket": ("grasp_pick", "place_into"), "place_bread_skillet": ("grasp_pick", "place_into"),
    "place_burger_fries": ("grasp_pick", "place_target"), "place_can_basket": ("grasp_pick", "place_into"),
    "place_cans_plasticbox": ("grasp_pick", "place_into"), "place_container_plate": ("grasp_pick", "place_target"),
    "place_dual_shoes": ("grasp_pick", "place_precise"), "place_empty_cup": ("grasp_pick", "place_target"),
    "place_fan": ("grasp_pick", "place_target"), "place_mouse_pad": ("grasp_pick", "place_target"),
    "place_object_basket": ("grasp_pick", "place_into"), "place_object_scale": ("grasp_pick", "place_target"),
    "place_object_stand": ("grasp_pick", "place_precise"), "place_phone_stand": ("grasp_pick", "place_precise"),
    "place_shoe": ("grasp_pick", "place_target"), "press_stapler": ("press", None),
    "put_bottles_dustbin": ("grasp_pick", "place_into"), "put_object_cabinet": ("grasp_pick", "place_into"),
    "rotate_qrcode": ("grasp_pick", "place_target"), "scan_object": ("grasp_hold", None),
    "shake_bottle": ("grasp_hold", None), "shake_bottle_horizontally": ("grasp_hold", None),
    "stack_blocks_three": ("grasp_pick", "place_precise"), "stack_blocks_two": ("grasp_pick", "place_precise"),
    "stack_bowls_three": ("grasp_pick", "place_precise"), "stack_bowls_two": ("grasp_pick", "place_precise"),
    "stamp_seal": ("grasp_pick", "place_precise"), "turn_switch": ("grasp_hold", None),
}
# notes on tasks whose open events are more than a plain release (to review)
NOTES = {
    "put_object_cabinet": "the close events include grasping the drawer handle (grasp_hold) as well as the object",
    "dump_bin_bigbin": "close = grasp the small bin; the open after pouring sets it down",
    "place_bread_skillet": "one arm holds the skillet (grasp_hold) while the other places the bread",
    "place_object_basket": "one arm may hold the basket (grasp_hold)",
    "place_can_basket": "one arm may hold the basket (grasp_hold)",
    "stamp_seal": "the open is the stamping release onto the colored mat (precise)",
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    args = ap.parse_args()
    assert len(TASKS) == 50
    json.dump({"groups": GROUPS, "labels": {t: {"C": c, "O": o} for t, (c, o) in TASKS.items()}}, open(args.out, "w"), indent=1)
    if args.md:
        rows = ["| group | meaning | tasks (close / open events) |", "|---|---|---|"]
        for g, desc in GROUPS.items():
            ts = [f"{t}{' (C)' if c == g and o != g else ' (O)' if o == g and c != g else ''}" for t, (c, o) in TASKS.items() if g in (c, o)]
            rows.append(f"| {g} | {desc} | {', '.join(ts)} |")
        rows += ["", "Notes to review:"] + [f"- {t}: {n}" for t, n in NOTES.items()]
        open(args.md, "w").write("# Contact-context phase groups (v1, for review)\n\n" + "\n".join(rows) + "\n")
    print({g: sum(g in v for v in TASKS.values()) for g in GROUPS})

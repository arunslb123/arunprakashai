"""Numbers for the drawings and films, from the same runs as the code blocks.

    python drawings.py      # writes drawings.json
"""
import contextlib
import io
import json

import torch
import torch.nn as nn

from blocks import B
from run import HERE, NINE, NINE_READY, SIX, SIX_READY, r, yes_no
from run_blocks import local


def yesno_path():
    """The training of the block yesno, looked at after some steps."""
    torch.manual_seed(0)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    rows = []
    for step in range(1001):
        scores = model(SIX)
        loss = yes_no(scores, SIX_READY)
        optimizer.zero_grad()
        loss.backward()
        w, b = model.weight.item(), model.bias.item()
        if step in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000):
            rows.append({
                "after_steps": step, "w": r(w, 3), "b": r(b, 3),
                "turns_on_day": r(-b / w, 2), "loss": r(loss.item(), 3),
                "slope_w": r(model.weight.grad.item(), 3),
                "slope_b": r(model.bias.grad.item(), 3),
                "scores": r(scores.detach().flatten(), 2),
                "shares": r(torch.sigmoid(scores).detach().flatten(), 3)})
        optimizer.step()
    return rows


def look_inside(model):
    """Every neuron and the answer, for each day and on a fine line."""
    fine = torch.arange(0.5, 9.51, 0.25)[:, None]
    with torch.inference_mode():
        w, b = model[0].weight.flatten(), model[0].bias
        out = {"w": r(w, 3), "b": r(b, 3),
               "turns_on_day": r(-b / w, 2),
               "out_w": r(model[2].weight.flatten(), 3),
               "out_b": r(model[2].bias.item(), 3)}
        for name, x in (("days", NINE), ("fine", fine)):
            after = torch.sigmoid(model[0](x))
            s = model(x).flatten()
            out[name] = {"day": r(x.flatten(), 2),
                         "neurons": r(after.T, 3), "score": r(s, 2),
                         "share": r(torch.sigmoid(s), 3)}
    return out


def bump():
    """Two neurons set by hand, and the eight that the block hidden trained."""
    hand = nn.Sequential(nn.Linear(1, 2), nn.Sigmoid(), nn.Linear(2, 1))
    with torch.no_grad():
        hand[0].weight.copy_(torch.tensor([[4.0], [4.0]]))
        hand[0].bias.copy_(torch.tensor([-14.0, -26.0]))
        hand[2].weight.copy_(torch.tensor([[10.0, -10.0]]))
        hand[2].bias.fill_(-5.0)
    with torch.inference_mode():
        right = int(((hand(NINE) > 0) == (NINE_READY == 1)).sum())
    return {"two_by_hand": {"days_right": right} | look_inside(hand)}


def from_blocks():
    """Runs the blocks and takes what the films show out of them."""
    names, out = {}, {}
    torch.manual_seed(0)
    skip = ("widths", "nobend", "blame_depth", "shifted", "digits_test")
    for name, b in B.items():
        if name in skip:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            for part in ("ready", "code", "after"):
                exec(compile(local(b[part]), name, "exec"), names)
        if name == "hidden":
            out["eight_trained"] = look_inside(names["model"])
        if name == "penguins_load":
            birds, x = names["birds"], names["x"]
            out["first_birds"] = [
                {"kind": birds.iloc[i]["species"], "sex": birds.iloc[i]["sex"],
                 "measured": [float(v) for v in birds.iloc[i, 1:5]],
                 "standardised": r(x[i], 3)} for i in range(6)]
            out["mean_of_267"] = r(names["mean"], 2)
            out["spread_of_267"] = r(names["spread"], 2)
        if name == "loader":
            torch.manual_seed(0)
            data = names["Penguins"](torch.arange(267), torch.arange(267))
            loader = names["DataLoader"](data, batch_size=32, shuffle=True)
            out["one_deal"] = [hand.tolist() for hand, _ in loader]
        if name == "one_digit":
            model, picture = names["model"], names["picture"]
            with torch.inference_mode():
                out["the_seven"] = {
                    "index": 0, "digit": names["answer"],
                    "pixels_0_to_255": (picture * 255).round().int()
                    .flatten().tolist(),
                    "after_relu": r(model[2](model[1](model[0](picture)))[0],
                                    3),
                    "scores": r(names["scores"], 3),
                    "shares": r(names["shares"], 4)}
    return out


if __name__ == "__main__":
    result = {"yesno": yesno_path()} | bump() | from_blocks()
    (HERE / "drawings.json").write_text(json.dumps(result) + "\n")
    for row in result["yesno"]:
        print(row["after_steps"], row["w"], row["b"], row["loss"],
              row["shares"])
    for name in ("two_by_hand", "eight_trained"):
        n = result[name]
        print(name, n.get("days_right"), n["turns_on_day"], n["out_w"],
              n["out_b"], n["days"]["share"])
    print([len(h) for h in result["one_deal"]],
          sorted(sum(result["one_deal"], [])) == list(range(267)))
    print(result["the_seven"]["scores"], result["the_seven"]["after_relu"])

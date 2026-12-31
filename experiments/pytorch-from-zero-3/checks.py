"""Small facts of the post, each checked in a second: python run.py checks"""
import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from shared import HERE, cut, save, weights_of, write_json

SEVEN = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0.]])
EDGE = torch.tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1.]])


def error_of(do):
    try: do()
    except Exception as error: return str(error)


def by_hand():
    """The window on the 5 x 5 seven: the nine products and their sum at every place."""
    places = []
    for row in range(3):
        for column in range(3):
            products = SEVEN[row:row + 3, column:column + 3] * EDGE
            places.append(dict(row=row, column=column, products=products.int().tolist(), sum=int(products.sum())))
    result = F.conv2d(SEVEN[None, None], EDGE[None, None])[0, 0]
    assert result.flatten().tolist() == [p["sum"] for p in places]
    moved = F.pad(SEVEN, (0, 0, 1, 0))[:5]                       # the seven one row lower
    return dict(places=places, result=result.int().tolist(), one_row_lower=F.conv2d(moved[None, None], EDGE[None, None])[0, 0].int().tolist(),
                with_a_rim=F.conv2d(SEVEN[None, None], EDGE[None, None], padding=1)[0, 0].int().tolist())


def batch_norm():
    """One digit in two different hands of 8: what the layer makes of it while training and in use."""
    from digits import load
    from deep import network
    x, y = load(True)
    torch.manual_seed(0)
    model = network(8, True)
    optimizer = torch.optim.Adam(model.parameters())
    for i in range(200):
        loss = F.cross_entropy(model(x[64 * i:64 * i + 64]), y[64 * i:64 * i + 64])
        optimizer.zero_grad(), loss.backward(), optimizer.step()
    hands = [torch.cat([x[:1], x[20000 + 7 * k:20007 + 7 * k]]) for k in (0, 1)]
    with torch.inference_mode():
        model.train()
        training = [model(h)[0].softmax(0)[y[0]].item() for h in hands]
        model.eval()
        use = [model(h)[0].softmax(0)[y[0]].item() for h in hands]
    return dict(digit=y[0].item(), share_of_the_right_digit_while_training=cut(training), in_use=cut(use))


def checks():
    out = dict(torch=torch.__version__.split("+")[0], by_hand=by_hand())
    linear = nn.Linear(50, 10)
    cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
    picture = torch.zeros(1, 1, 28, 28)
    out["wrong_linear"] = error_of(lambda: linear(cnn(picture)))
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        lazy = nn.Sequential(*cnn, nn.LazyLinear(10))
        lazy(picture)
    out["lazy_linear"] = dict(shape=list(lazy[-1].weight.shape), warnings=[str(w.message)[:200] for w in said])
    out["wrong_stack"] = error_of(lambda: cnn[3](picture))
    filters = nn.Conv2d(16, 32, 3, padding=1)
    out["weights"] = dict(conv_16_to_32=weights_of(filters), by_hand=32 * (3 * 3 * 16 + 1), linear_between_the_same_sizes=16 * 14 * 14 * 32 * 14 * 14 + 32 * 14 * 14,
                          linear_at_28=16 * 28 * 28 * 32 * 28 * 28 + 32 * 28 * 28, cnn={"conv 1": 16 * 10, "conv 2": 4640, "linear": 1568 * 10 + 10, "all": 160 + 4640 + 15690})
    out["multiplications"] = dict(straight=14 * 14 * 5 * 5 * 32 * 64, thin=14 * 14 * 32 * 8, then=14 * 14 * 5 * 5 * 8 * 64, both=14 * 14 * 32 * 8 + 14 * 14 * 5 * 5 * 8 * 64)
    out["multiplications"]["share"] = round(out["multiplications"]["both"] / out["multiplications"]["straight"], 4)
    best_note = torch.tensor([[1., -1., -1., -1.]])
    out["note_as_scores"] = dict(loss=F.cross_entropy(best_note, torch.tensor([0])).item(), formula=math.log(1 + 3 * math.exp(-2)))
    table = nn.Embedding(30, 4, padding_idx=0)
    table(torch.tensor([[3, 0, 0]])).sum().backward()
    out["padding_idx"] = dict(row_0=table.weight[0].tolist(), slope_of_row_0=table.weight.grad[0].tolist(), slope_of_row_3=table.weight.grad[3].tolist())
    x = torch.zeros(2, 12, 16)
    notes, last = nn.GRU(16, 43, batch_first=True, bidirectional=True)(x)
    out["both_directions"] = dict(notes=list(notes.shape), last=list(last.shape))
    notes, (last, note) = nn.LSTM(16, 43, batch_first=True)(torch.randn(64, 12, 16))
    pair = (last, note)                                          # what `last` is when only the cell is changed, and the next line isn't
    out["lstm"] = dict(notes=list(notes.shape), last=list(last.shape), note=list(note.shape), last_is_the_last_row_of_notes=torch.equal(last[0], notes[:, -1]),
                       error_with_the_old_line=error_of(lambda: F.cross_entropy(nn.Linear(43, 10)(pair[-1]), torch.zeros(64, dtype=torch.long))))
    out["without_batch_first"] = list(nn.GRU(16, 43)(x)[1].shape)
    out["shortcut"] = {}
    for shortcut in (False, True):                               # 5 goes in, the block multiplies by 0.1, the blame 2 comes back
        value = torch.tensor(5., requires_grad=True)
        made = 0.1 * value + (value if shortcut else 0)
        made.backward(torch.tensor(2.))
        out["shortcut"]["with" if shortcut else "without"] = dict(out=round(made.item(), 3), blame=round(value.grad.item(), 3))
    out["batch_norm"] = batch_norm()
    print({k: v for k, v in out.items() if k != "by_hand"}, flush=True)
    write_json(HERE / "figures" / "checks.json", out)


if __name__ == "__main__":
    checks()

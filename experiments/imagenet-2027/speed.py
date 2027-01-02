"""How fast is AlexNet when its photos are already unpacked? python speed.py [steps]

In train.py the card unpacks the JPEG files while AlexNet trains, and the modern network gets photos that were unpacked before.
Here 16,384 photos are unpacked first and then used again and again, so that the clock sees only the training."""
import json, sys, time
import torch
import torch.nn.functional as F

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
sys.argv = ['speed.py']
import train as T

torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
store = T.Jpegs('train')
pick = torch.randperm(store.n)[:16384]
ready = [store.take(p) for p in pick.split(1024)]
net = T.AlexNet().to(T.DEV, memory_format=torch.channels_last)
many, few = [q for q in net.parameters() if q.ndim > 1], [q for q in net.parameters() if q.ndim <= 1]
sgd = torch.optim.SGD([{'params': many, 'weight_decay': 5e-4}, {'params': few, 'weight_decay': 0}], lr=0.001, momentum=0.9, fused=True)


def forward_loss(x, y):
    with torch.autocast(T.DEV, torch.bfloat16):
        out = net(x)
    return F.cross_entropy(out.float(), y)


step_fn = torch.compile(forward_loss, dynamic=False)
g = torch.Generator(device=T.DEV).manual_seed(1)


def go(steps):
    for i in range(steps):
        x, y = ready[i // 8 % 16]
        j = i % 8 * 128
        x, y = T.alex_train_view((x[j:j + 128], y[j:j + 128]), g)
        step_fn(x, y).backward()
        sgd.step()
        net.zero_grad(set_to_none=True)
    torch.cuda.synchronize()


go(300)
t = time.time()
go(STEPS)
t = time.time() - t
r = {'name': 'alexnet, photos already unpacked', 'steps': STEPS, 'seconds': round(t, 2), 'photos_per_second': round(STEPS * 128 / t)}
print(json.dumps(r))
open(f'{T.OUT}/speed.jsonl', 'a').write(json.dumps(r) + '\n')

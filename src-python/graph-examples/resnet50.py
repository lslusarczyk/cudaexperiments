# shows real influence on production inference without using Eager Mode
# model -> torch.compile -> with or without CUDA graphs
# these are image classificatoin models

import torch
import torchvision.models as models
import time
import argparse

parser = argparse.ArgumentParser(description="Testing CUDA Graphs.")
parser.add_argument("--graphs", action="store_true", help="Use CUDA Graphs.")
parser.add_argument("--profiler", action="store_true", help="Use profiler.")
parser.add_argument("--logs", action="store_true", help="Log if cuda graphs are used or not.")  # alternatively set TORCH_LOGS="inductor,cuda_graphs"
parser.add_argument("--autographs", action="store_true", help="Automatic use of graphs in torch.compile and with kernel fusions")
parser.add_argument("--iter", type=int, default=3000, help="Number of iterations")
parser.add_argument("--model", type=str, choices=['resnet', 'transformer', 'retina'], default='resnet', help="Which model to use.")
args = parser.parse_args()

torch.set_float32_matmul_precision('high')

device = "cuda"

if args.logs:
    import torch._logging
    import logging
    # TORCHINDUCTOR_CUDA_GRAPHS=1 <- force graphs ??
    # https://docs.pytorch.org/docs/stable/generated/torch._logging.set_logs.html
    torch._logging.set_logs(graph_breaks=True)

if args.model == 'resnet':
    # CNN - convolutional net
    print("resnet50 model to device")
    model = models.resnet50().to(device).eval()
elif args.model == 'transformer':
    import timm
    # vit: Vision Transformer
    # base: model size
    # patch16; spliting image into 16x16 patches (14x14 patches grid)
    # 224: expected image resolution
    # like in NLP: layernorm, attention, matmul, softmax, matmul, mlp. gelu - many small kernels
    
    model = timm.create_model("vit_base_patch16_224", pretrained=False).cuda().eval()
elif args.model == 'retina':
    model = models.detection.retinanet_resnet50_fpn(weights=None)
else:
    raise RuntimeError(f"unknown model {args.model}")


if args.autographs:
    print("compile it with reduce-overhead")
    torch.compile(model, mode="reduce-overhead")
else:
    print("compile it")
    model = torch.compile(model)

# look for https://docs.pytorch.org/docs/stable/generated/torch.compile.html
# torch._inductor.list_mode_options()
# see options, in particular
# triton.cudagraphs which will reduce the overhead of python with CUDA graphs

print("fill random")  # one image in a batch 3 channels, 224x224 pixels
if args.model == 'retina':
    static_x = torch.randn(3,800,800,device=device)
    x = [static_x]
else:
    x = torch.randn(1, 3, 224, 224, device=device)

schedule = torch.profiler.schedule(
    wait=10, warmup=20, active=60, repeat=1)

print("warmup")
for _ in range(50):
    model(x)
    
print("synchronize after warmup")
torch.cuda.synchronize()

N = args.iter

if args.graphs:
    print("prepare graph")
    g = torch.cuda.CUDAGraph()

    static_x = x.clone()

    with torch.cuda.graph(g):
        static_y = model(static_x)

    print(f"graph case: start {N} iterations measured")
    start = time.time()

    if args.profiler:
        with torch.profiler.profile(schedule=schedule, acc_events=True, activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                static_x.copy_(x)
                g.replay()
                prof.step()
    else:
        for _ in range(N):
            static_x.copy_(x)
            g.replay()
            
else:
    
    print(f"non-graph case, start {N} iterations measured")
    start = time.time()

    if args.profiler:
        with torch.profiler.profile(schedule=schedule, acc_events=True, activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(N):
                model(x)
                prof.step()
    else:
        for _ in range(N):
            model(x)
        

torch.cuda.synchronize()
end_time = time.time()

if args.profiler:
    print(prof.key_averages().table(sort_by="self_cuda_time_total"))

print(f"Latency: {1000*(end_time - start)/N:.3f} msec")


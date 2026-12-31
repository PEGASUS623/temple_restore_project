import os, torch
assert torch.cuda.is_available(), "No GPU. Choose Runtime > Change runtime type > T4 GPU."
REPO = "/content/Hunyuan3D-2"
if not os.path.exists(REPO):
    !git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2 {REPO}
!rm -rf /content/temple
!git clone --depth 1 https://github.com/PEGASUS623/temple_restore_project /content/temple
!pip install -q -r {REPO}/requirements.txt
!pip install -q "transformers==4.57.6" "diffusers==0.35.2" "huggingface_hub>=0.34,<1.0" "gradio==5.49.1" ultralytics scipy trimesh
!pip uninstall -y -q torchao

open('/content/colour.py','w').write(r'''
import trimesh,numpy as np,json,struct
from PIL import Image
from scipy.ndimage import binary_opening,binary_fill_holes,gaussian_filter,map_coordinates,maximum_filter
m=trimesh.load('/content/shape.glb',force='mesh');m.merge_vertices()
rgba=np.asarray(Image.open('/content/cutout.png').convert('RGBA'),float)/255
img=rgba[...,:3];H,W,_=img.shape
mask=binary_fill_holes(binary_opening(rgba[...,3]>0.5,iterations=2))
ys,xs=np.nonzero(mask);x0,x1=np.percentile(xs,[0.01,99.99]);y0,y1=np.percentile(ys,[0.01,99.99])
V=m.vertices.copy();N=m.vertex_normals.copy();lo,hi=m.bounds
u=x0+(V[:,0]-lo[0])/(hi[0]-lo[0])*(x1-x0); v=y1-(V[:,1]-lo[1])/(hi[1]-lo[1])*(y1-y0)
def samp(a): return map_coordinates(a,[v,u],order=1,mode='nearest')
# front visibility (500k samples to avoid RAM spikes on Colab)
p,_=trimesh.sample.sample_surface(m,500000,seed=2)
G=600
def cell(q): return (((q[:,1]-lo[1])/2*G*1).astype(int).clip(0,G-1),((q[:,0]-lo[0])/2*G).astype(int).clip(0,G-1))
zb=np.full((G,G),-9.0);np.maximum.at(zb,cell(p),p[:,2]);vis=(V[:,2]>zb[cell(V)]-0.025)
inside=samp(mask.astype(float))>0.9
w=np.clip((N[:,2]-0.05)/0.45,0,1)*vis*inside
col=np.stack([samp(img[...,i]) for i in range(3)],1)
import sys
if len(sys.argv)>1 and sys.argv[1]=="four":
    # repeat the front photo on all four sides of a symmetric pillar
    cx=(lo[0]+hi[0])/2; cz=(lo[2]+hi[2])/2
    X=V[:,0]-cx; Z=V[:,2]-cz
    total=np.zeros(len(V)); side=np.zeros((len(V),3))
    for h,facing in ((X,N[:,2]),(-Z,N[:,0]),(-X,-N[:,2]),(Z,-N[:,0])):
        uu=(x0+x1)/2+h/(hi[0]-lo[0])*(x1-x0)
        at=lambda a:map_coordinates(a,[v,uu],order=1,mode='nearest')
        wt=np.clip(facing,0,1)**4*(at(mask.astype(float))>0.9)
        side+=np.stack([at(img[...,i]) for i in range(3)],1)*wt[:,None]; total+=wt
    col=side/np.maximum(total,1e-6)[:,None]; w=np.clip(total*2,0,1)
# stone colour for hidden sides: median tone with grain
med=np.median(img[mask],0)
rng=np.random.default_rng(3);g=rng.normal(0,1,(64,64,64))
g=gaussian_filter(g,0.7);idx=((V-lo)*90).astype(int)%64
stone=np.clip(med*(1+0.16*g[tuple(idx.T)])[:,None],0,1)
C=col*w[:,None]+stone*(1-w[:,None])
# carve fine detail from photo light and shade
L=img.mean(2);hp=gaussian_filter(L,2)-gaussian_filter(L,18)
d=np.clip(samp(hp),-0.2,0.2)*0.05*w
m.vertices=V+N*d[:,None]
P=m.vertices.astype('<f4');Nn=m.vertex_normals.astype('<f4');F=m.faces.astype('<u4')
lin=np.where(C<=0.04045,C/12.92,((C+0.055)/1.055)**2.4).astype('<f4')
blobs=[P.tobytes(),Nn.tobytes(),lin.tobytes(),F.tobytes()]
views=[];off=0
for i,b in enumerate(blobs):
    views.append({"buffer":0,"byteOffset":off,"byteLength":len(b),"target":34963 if i==3 else 34962});off+=len(b)
acc=[{"bufferView":i,"componentType":5126,"count":len(P),"type":"VEC3"} for i in range(3)]
acc[0]["min"]=P.min(0).tolist();acc[0]["max"]=P.max(0).tolist()
acc.append({"bufferView":3,"componentType":5125,"count":F.size,"type":"SCALAR"})
j={"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3,"material":0}]}],
"materials":[{"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":0.9}}],
"buffers":[{"byteLength":off}],"bufferViews":views,"accessors":acc}
js=json.dumps(j).encode();js+=b' '*(-len(js)%4);bn=b''.join(blobs)
with open('/content/restored.glb','wb') as f:
    f.write(struct.pack('<4sII',b'glTF',2,28+len(js)+len(bn))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(bn),b'BIN\0')+bn)
''')

open('/content/app.py','w').write(r'''
import os, shutil, uuid, trimesh, subprocess, cv2, numpy as np, torch, gradio as gr
from PIL import Image
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, map_coordinates,
                           binary_fill_holes, binary_opening)
import sys
sys.path.insert(0, "/content/temple/models")
from detect import detect_damage  # the team's detector: whole image plus tiles
from rembg import remove, new_session
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

session = new_session("u2net")  # small model, uses much less RAM
pipe = None

def detect(img, conf, extra):
    path = "/content/upload_%s.png" % uuid.uuid4().hex[:8]
    cv2.imwrite(path, img)
    found = detect_damage(path, conf=conf)
    detect.report = ["%s, %.0f%% confidence, %s severity" % (
        d["label"].replace("_", " "), d["confidence"] * 100, d["severity"])
        for d in found["detections"]]
    boxes = [d["box"] for d in found["detections"]]
    detected = len(boxes)
    for part in (extra or "").split(";"):
        if part.strip():
            values = [int(v) for v in part.split(",")]
            if len(values) != 4:
                raise gr.Error("Extra boxes must look like x1,y1,x2,y2")
            boxes.append(values)
    marked = cv2.imread(found["annotated_image"])  # labelled picture from detect.py
    t = max(2, img.shape[1] // 300)
    for x1, y1, x2, y2 in boxes[detected:]:  # boxes typed by the user
        cv2.rectangle(marked, (x1, y1), (x2, y2), (255, 0, 0), t)
    return boxes, marked

def edges(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(m, (0, 0), 2)

def match_score(img, cand, ring):
    if ring.sum() < 200:
        return 0.0
    a, b = edges(img)[ring], edges(cand)[ring]
    a, b = a - a.mean(), b - b.mean()
    return max(0.0, float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))) * 100

def around(box, mask):
    H, W = mask.shape
    x1, y1, x2, y2 = box
    p = max(30, (x2 - x1) // 2, (y2 - y1) // 2)
    ring = np.zeros((H, W), bool)
    ring[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p] = True
    return ring & (mask == 0)

def aligned(img, ref, box, mask):
    """Tier 2: line up another photo with ORB and a homography."""
    H, W = mask.shape
    orb = cv2.ORB_create(8000)
    k1, d1 = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 255 - mask)
    if d1 is None or d2 is None:
        return 0.0, None, None
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2),
               key=lambda x: x.distance)[:500]
    if len(m) < 10:
        return 0.0, None, None
    M, good = cv2.findHomography(np.float32([k1[x.queryIdx].pt for x in m]),
                                 np.float32([k2[x.trainIdx].pt for x in m]), cv2.RANSAC, 5)
    if M is None or good.sum() < 10:
        return 0.0, None, None
    cand = cv2.warpPerspective(ref, M, (W, H))
    cover = cv2.warpPerspective(np.full(ref.shape[:2], 255, np.uint8), M, (W, H)) > 0
    x1, y1, x2, y2 = box
    if cover[y1:y2, x1:x2].mean() < 0.95:
        return 0.0, None, None
    return match_score(img, cand, around(box, mask) & cover), cand, cover

def blend(img, cand, cover, part):
    k = max(15, img.shape[1] // 60) | 1
    ring = (cv2.dilate(part, np.ones((k, k), np.uint8)) > 0) & (part == 0) & cover
    shift = img[ring].astype(float).mean(0) - cand[ring].astype(float).mean(0) if ring.any() else 0
    toned = np.clip(cand + shift, 0, 255)
    soft = (cv2.GaussianBlur(part, (k, k), 0) / 255.0 * cover)[..., None]
    return (img * (1 - soft) + toned * soft).astype(np.uint8)

painter = None
def generate(img, box, part):
    """Tier 3A: LaMa continues the surrounding stone into the damage (no text prompt)."""
    global painter
    if painter is None:
        import onnxruntime
        path = "/content/lama_fp32.onnx"
        if not os.path.exists(path):
            torch.hub.download_url_to_file(
                "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx", path)
        painter = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    H, W = part.shape
    x1, y1, x2, y2 = box
    tile = min(max(96, W // 6, 2 * max(x2 - x1, y2 - y1)), H, W)
    cand, todo = img.copy(), part.copy()
    ys, xs = np.nonzero(part)
    for y, x in zip(ys, xs):  # top to bottom, each fill helps the next
        if not todo[y, x]:
            continue
        left = int(min(max(x - tile // 2, 0), W - tile))
        top = int(min(max(y - tile // 4, 0), H - tile))
        area = np.s_[top:top + tile, left:left + tile]
        a = cv2.resize(cv2.cvtColor(cand[area], cv2.COLOR_BGR2RGB), (512, 512),
                       interpolation=cv2.INTER_CUBIC)
        a = a.transpose(2, 0, 1)[None].astype(np.float32) / 255
        m = cv2.resize(todo[area], (512, 512), interpolation=cv2.INTER_NEAREST)
        m = (m[None, None] > 0).astype(np.float32)
        out = painter.run(None, {"image": a, "mask": m})[0][0].transpose(1, 2, 0)
        out = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (tile, tile),
                         interpolation=cv2.INTER_AREA)
        filled = todo[area] > 0
        cand[area][filled] = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)[filled]
        todo[area] = 0
    # put stone grain back, copied from just beside the damage
    shifted = np.roll(img, tile // 3, axis=1).astype(np.float32)
    grain = shifted - cv2.GaussianBlur(shifted, (0, 0), 2)
    cand = np.where(part[..., None] > 0, np.clip(cand + 0.6 * grain, 0, 255), cand).astype(np.uint8)
    return blend(img, cand, np.ones((H, W), bool), part)

def cracks(img, part):
    """Thin, dark, long lines inside the box: the crack itself, not the carving around it."""
    W = img.shape[1]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    size = max(9, W // 60) | 1
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    mask = np.zeros(gray.shape, np.uint8)
    for contrast, darkness in ((40, 90), (28, 125)):  # deep cracks, then faint ones
        dark = ((hat > contrast) & (gray < darkness) & (part > 0)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
        for i in range(1, n):
            w, h = stats[i, 2], stats[i, 3]
            if max(w, h) > W / 9 and max(w, h) > 3 * min(w, h):  # long and narrow
                mask[labels == i] = 255
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))

sd_model = None
def generate_sd(img, box, part):
    """Tier 3B: Stable Diffusion 1.5 Inpainting (512x512, safe for Colab T4)."""
    global sd_model
    if sd_model is None:
        from diffusers import AutoPipelineForInpainting
        sd_model = AutoPipelineForInpainting.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting",
            torch_dtype=torch.float16, variant="fp16")
        sd_model.enable_model_cpu_offload()
        sd_model.enable_vae_tiling()
    H, W = part.shape
    x1, y1, x2, y2 = box
    side = min(max(256, int(max(x2 - x1, y2 - y1) * 1.3)), H, W)
    left = min(max((x1 + x2 - side) // 2, 0), W - side)
    top = min(max((y1 + y2 - side) // 2, 0), H - side)
    area = np.s_[top:top + side, left:left + side]
    out = sd_model(
        prompt="plain weathered granite stone, same texture as surroundings, photo",
        negative_prompt="new ornament, figure, text, crack, hole",
        image=Image.fromarray(cv2.cvtColor(img[area], cv2.COLOR_BGR2RGB)).resize((512, 512)),
        mask_image=Image.fromarray(part[area]).resize((512, 512)),
        height=512, width=512, strength=0.99,
        num_inference_steps=30, guidance_scale=6.0).images[0]
    cand = img.copy()
    cand[area] = cv2.resize(cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR), (side, side))
    return blend(img, cand, np.ones((H, W), bool), part)

NAMES = ["Tier 2: Cloned from sister pillar",
         "Tier 3A: AI-Suggested by LaMa (Unverified)",
         "Tier 3B: AI-Suggested by Stable Diffusion 1.5 (Unverified)"]

def options(img, ref, boxes, threshold, painted):
    """Make one complete proposal per tier (Tier 1 removed)."""
    H, W = img.shape[:2]
    boxes = [[max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])] for b in boxes]
    boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    mask = np.zeros((H, W), np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = 255
    results, notes = [], []
    for tier, name in enumerate(NAMES):
        out, scores = img.copy(), []
        try:
            for box in boxes:
                part = np.zeros((H, W), np.uint8)
                part[box[1]:box[3], box[0]:box[2]] = 255
                if tier >= 1:
                    if painted.any():  # fill exactly what the user painted
                        hole = cv2.bitwise_and(painted, part)
                    else:
                        small = np.count_nonzero(part) <= 0.04 * H * W
                        hole = part if small else cracks(img, part)
                    if not hole.any():
                        continue
                    out = (generate if tier == 1 else generate_sd)(out, box, hole)
                    scores.append(None)
                    continue
                found = [aligned(img, ref, box, mask)] if ref is not None else []
                found = [f for f in found if f[1] is not None]
                if found:
                    score, cand, cover = max(found, key=lambda f: f[0])
                    out = blend(out, cand, cover, part)
                    scores.append(score)
        except Exception as error:
            notes.append(f"{name}: failed ({error})")
            continue
        if not scores:
            notes.append(f"{name}: not available (no usable match or photo, or no crack found for AI fill)")
            continue
        caption = f"{name} | {len(scores)} of {len(boxes)} areas"
        if tier == 0:
            average = sum(scores) / len(scores)
            caption += f" | {average:.0f}% visual match"
            if min(scores) < threshold:
                caption += " (LOW)"
        results.append((out, caption))
    return results, notes

def detailed(bgr, path):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    if (edge.min(1) > 235).mean() > 0.9:
        mask = binary_fill_holes(binary_opening(rgb.min(2) <= 235, iterations=2))
    else:
        mask = np.array(remove(Image.fromarray(rgb), session=session))[..., 3] > 127
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise gr.Error("No pillar found in the photo.")
    rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H, W = mask.shape
    lum = rgb.mean(2) / 255
    relief = gaussian_filter(lum, 1.2) - gaussian_filter(lum, H / 100)
    NR, NC = 540, 156
    rows = np.linspace(2, H - 3, NR)
    cx = np.median([np.nonzero(r)[0].mean() for r in mask[H // 3:2 * H // 3] if r.any()])
    half = []
    for y in rows:
        x = np.nonzero(mask[int(y)])[0]
        half.append(min(cx - x.min(), x.max() - cx) if len(x) else 8)
    half = np.maximum(gaussian_filter1d(np.array(half, float), 1), 8)
    T, Y = np.meshgrid(np.linspace(-1, 1, NC), rows)
    R = half[:, None]
    U = np.clip(cx + T * R, 0, W - 1)
    d = np.clip(map_coordinates(relief, [Y, U], order=1), -0.25, 0.25) * H * 0.026
    d += H * 0.01 * np.clip((0.45 - np.abs(T)) * 12, 0, 1) * np.clip((Y / H - 0.25) * 40, 0, 1)
    d *= np.clip((1 - np.abs(T)) * 8, 0, 1)
    x, y, z = T * R, H - Y, R + d
    uv = np.stack([U / (W - 1), 1 - Y / (H - 1)], -1).reshape(-1, 2)
    i = np.arange(NR * NC).reshape(NR, NC)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    F = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    turns = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    V = np.vstack([np.stack([c * x + s * z, y, c * z - s * x], -1).reshape(-1, 3) for c, s in turns])
    faces = np.vstack([F + k * NR * NC for k in range(4)])
    UV = np.tile(uv, (4, 1))
    for row, flip in ((0, False), (NR - 1, True)):
        r, yy, n = half[row], H - rows[row], len(V)
        V = np.vstack([V, [[-r, yy, r], [r, yy, r], [r, yy, -r], [-r, yy, -r]]])
        UV = np.vstack([UV, [[0.45, 0.5], [0.55, 0.5], [0.55, 0.55], [0.45, 0.55]]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        faces = np.vstack([faces, n + (f[:, ::-1] if flip else f)])
    tex = Image.fromarray(rgb)
    tex.thumbnail((2048, 2048))
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
    trimesh.Trimesh((V - [0, H / 2, 0]) / (H / 2), faces, process=False,
        visual=trimesh.visual.TextureVisuals(uv=UV, material=mat)).export(path, include_normals=True)
    return path

def to_bgr(a):
    return None if a is None else cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
def to_rgb(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

depth_model = None
def panel(bgr, path):
    """Carving panel: the whole photo on the front, raised as a relief."""
    global depth_model
    H, W = bgr.shape[:2]
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    detail = gaussian_filter(lum, 1.2) - gaussian_filter(lum, max(H, W) / 80)
    try:
        if depth_model is None:
            from transformers import pipeline
            depth_model = pipeline("depth-estimation",
                                   model="depth-anything/Depth-Anything-V2-Small-hf", device=-1)
        out = depth_model(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        depth = np.array(out["depth"].resize((W, H)), np.float32) / 255
    except Exception as error:
        print("Depth model failed, using light and shade only:", error)
        depth = np.zeros((H, W), np.float32)
    height = depth * 0.12 + np.clip(detail, -0.25, 0.25) * 0.06
    long = max(H, W)
    NR, NC = max(2, round(500 * H / long)), max(2, round(500 * W / long))
    Y, X = np.meshgrid(np.linspace(0, H - 1, NR), np.linspace(0, W - 1, NC), indexing="ij")
    z = map_coordinates(height, [Y, X], order=1) * 2
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 0
    V = np.stack([(X - W / 2) * 2 / long, (H / 2 - Y) * 2 / long, z], -1).reshape(-1, 3)
    uv = np.stack([X / (W - 1), 1 - Y / (H - 1)], -1).reshape(-1, 2)
    i = np.arange(NR * NC).reshape(NR, NC)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    faces = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    x, y, back = W / long, H / long, -0.08
    corners = [[-x, y, 0], [-x, -y, 0], [x, -y, 0], [x, y, 0],
               [-x, y, back], [-x, -y, back], [x, -y, back], [x, y, back]]
    n = len(V)
    V = np.vstack([V, corners])
    uv = np.vstack([uv, np.tile([0.01, 0.01], (8, 1))])
    walls = []
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        walls += [[a, a + 4, b + 4], [a, b + 4, b]]
    walls += [[4, 7, 6], [4, 6, 5]]
    faces = np.vstack([faces, np.array(walls) + n])
    tex = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    tex.thumbnail((2048, 2048))
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
    trimesh.Trimesh(V, faces, process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat)).export(path, include_normals=True)
    return path

def make3d(bgr, key, mode):
    path = f"/content/outputs/{key}.glb"
    if mode == "Square pillar":
        return detailed(bgr, path)
    if mode == "Carving panel":
        return panel(bgr, path)
    global pipe
    if pipe is None:
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini")
    cut = remove(Image.fromarray(to_rgb(bgr)), session=session, bgcolor=[255, 255, 255, 0])
    cut.save("/content/cutout.png")
    pipe(image=cut, num_inference_steps=50, octree_resolution=256,
         num_chunks=8000)[0].export("/content/shape.glb")
    subprocess.run(["python", "/content/colour.py", "front"], check=True)
    shutil.copy("/content/restored.glb", path)
    torch.cuda.empty_cache()
    return path

def run(damaged, reference, threshold, conf, extra, mode, editor):
    if damaged is None:
        raise gr.Error("Upload the damaged photo first.")
    img = to_bgr(damaged)
    boxes, marked = detect(img, conf, extra)
    painted = np.zeros(img.shape[:2], np.uint8)
    for layer in (editor or {}).get("layers", []):
        if layer is not None and layer.ndim == 3 and layer.shape[2] == 4:
            alpha = cv2.resize(layer[..., 3], (img.shape[1], img.shape[0]))
            painted[alpha > 20] = 255
    if painted.any():
        n, _, stats, _ = cv2.connectedComponentsWithStats(painted)
        boxes = [[int(x), int(y), int(x + w), int(y + h)]
                 for x, y, w, h, a in stats[1:n] if a > 30]
        marked[painted > 0] = (0.5 * marked[painted > 0] + [127, 0, 127]).astype(np.uint8)
    if not boxes:
        raise gr.Error("No damage found. Paint over it, or lower the sensitivity value.")
    results, notes = options(img, to_bgr(reference), boxes, threshold, painted)
    gallery = [(to_rgb(picture), caption) for picture, caption in results]
    note = f"{len(boxes)} damaged area(s). Click a proposal to see it in 3D.  \n" + "  \n".join(notes)
    note += "  \n**Detections:**  \n" + "  \n".join(detect.report)
    run_id = uuid.uuid4().hex[:8]
    before = make3d(img, run_id + "_damaged", mode)
    yield to_rgb(marked), gallery, results, run_id, None, before, note

def choose(results, run_id, mode, evt: gr.SelectData):
    picture, caption = results[evt.index]
    return make3d(picture, f"{run_id}_option{evt.index}", mode), "**Showing:** " + caption

os.makedirs("/content/outputs", exist_ok=True)
with gr.Blocks(title="Temple Restore") as demo:
    gr.Markdown("# Temple Restore\nProposed restorations for expert review. "
                "Match % is a visual similarity score, not proof of historical accuracy.")
    with gr.Row():
        damaged = gr.Image(label="Damaged photo")
        reference = gr.Image(label="Intact sister pillar (Tier 2, optional)")
    editor = gr.ImageEditor(type="numpy", label="Paint over the damage (best results)",
                            sources=(), layers=False,
                            brush=gr.Brush(colors=["#ff0000"], color_mode="fixed"))
    damaged.upload(
        lambda picture: None if picture is None else {"background": picture, "layers": [], "composite": picture},
        damaged, editor
    )
    threshold = gr.Slider(30, 90, value=60, label="Mark matches below this % as LOW")
    conf = gr.Slider(0.05, 0.6, value=0.15, label="Detection sensitivity (lower finds more)")
    extra = gr.Textbox(label="Damage the model missed: x1,y1,x2,y2 ; x1,y1,x2,y2")
    mode = gr.Radio(["Square pillar", "Carving panel", "Sculpture (AI)"],
                    value="Carving panel", label="What is in the photo?")
    button = gr.Button("Analyse and restore", variant="primary")
    status = gr.Markdown()
    marked = gr.Image(label="Detected damage")
    gallery = gr.Gallery(label="Proposed restorations (click one)", columns=3, allow_preview=False)
    model = gr.Model3D(label="3D preview of the selected proposal")
    before = gr.Model3D(label="Damaged pillar in 3D")
    results, run_id = gr.State([]), gr.State("")
    button.click(run, [damaged, reference, threshold, conf, extra, mode, editor],
                 [marked, gallery, results, run_id, model, before, status])
    gallery.select(choose, [results, run_id, mode], [model, status])

demo.queue().launch(share=True, allowed_paths=["/content/outputs"])
''')

!cd {REPO} && PYTHONPATH={REPO} python -u /content/app.py

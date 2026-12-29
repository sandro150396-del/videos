# Personagem fixo + cenas (FLUX.2 klein 4B, Apache 2.0)
import torch,time,os,gc
from diffusers import Flux2KleinPipeline
from PIL import Image
os.makedirs('/content/cenas',exist_ok=True)
t0=time.time()
VR=torch.cuda.get_device_properties(0).total_memory/1e9; print(torch.cuda.get_device_name(0),round(VR),'GB',flush=True)
if VR<20: raise SystemExit('PARADO: placa pequena. Desligue a maquina, nada foi baixado.')
pipe=Flux2KleinPipeline.from_pretrained('black-forest-labs/FLUX.2-klein-4B',torch_dtype=torch.bfloat16)
T4=torch.cuda.get_device_properties(0).total_memory<20e9  # placa menor: imagens menores e carga por camadas
pipe.to('cuda') if VR>35 else pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
print(torch.cuda.get_device_name(0),'modo T4' if T4 else 'modo L4',flush=True)
STYLE='Stylized 3D animated feature film still, soft detailed fur, expressive eyes, warm cinematic light, vertical composition. '
DOG='a medium-sized Brazilian caramel mixed-breed dog, short golden-tan fur, slim body, floppy ears, white chest patch, dark nose, wearing a thick black collar with one small round glowing green light'
MAN='a Brazilian man in his thirties, brown skin, short curly black hair, short beard, mustard yellow t-shirt, blue jeans'
def gen(prompt,name,seed,refs=None,w=704,h=1280):
    if T4: w,h=(512,512) if w==h else (480,832)
    kw=dict(image=refs) if refs else {}
    im=pipe(prompt=prompt,height=h,width=w,guidance_scale=1.0,num_inference_steps=4,generator=torch.Generator('cuda').manual_seed(seed),**kw).images[0]
    im.save(f'/content/cenas/{name}.png'); print(name,im.size,round(time.time()-t0),'s',flush=True); return im
dog=gen(STYLE+'Character reference, full body side three-quarter view of '+DOG+', standing on four legs, plain light grey background.','ref_cao',11,w=1024,h=1024)
man=gen(STYLE+'Character reference, full body front view of '+MAN+', plain light grey background.','ref_homem',12,w=704,h=1280)
c1=gen(STYLE+'The same dog from image 1 sits by the front door inside a simple cozy Brazilian living room, tiled floor, looking up at the closed door, waiting, late afternoon sun through the window. Full body visible.','c1',21,[dog])
c2=gen(STYLE+'The same man from image 2 kneels on the living room floor with one hand on the head of the same dog from image 1, both facing each other, side view, full bodies visible, sunset light.','c2',22,[dog,man])
c3=gen(STYLE+'The same dog from image 1 running happily on a dirt street of a small Brazilian town, colorful simple houses, side view, full body with four legs visible, golden sunset.','c3',23,[dog])
ims=[dog.resize((400,400)),man.resize((220,400))]+[x.resize((220,400)) for x in (c1,c2,c3)]
sh=Image.new('RGB',(sum(i.width for i in ims),400)); x=0
for i in ims: sh.paste(i,(x,0)); x+=i.width
sh.save('/content/cenas/folha.jpg')
print('VRAM pico',round(torch.cuda.max_memory_allocated()/2**30,1),'GB')

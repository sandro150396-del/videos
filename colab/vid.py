# Movimento a partir das cenas (Wan2.2 TI2V 5B, Apache 2.0)
import torch,time,subprocess
from diffusers import WanImageToVideoPipeline,AutoencoderKLWan
from diffusers.utils import export_to_video
from PIL import Image
M='Wan-AI/Wan2.2-TI2V-5B-Diffusers'; t0=time.time()
VR=torch.cuda.get_device_properties(0).total_memory/1e9
if VR<20: raise SystemExit('PARADO: placa pequena.')
T4=torch.cuda.get_device_properties(0).total_memory<20e9  # placa menor: FP16, trecho curto
print(torch.cuda.get_device_name(0),'modo T4' if T4 else 'modo L4',flush=True)
vae=AutoencoderKLWan.from_pretrained(M,subfolder='vae',torch_dtype=torch.float32)
pipe=WanImageToVideoPipeline.from_pretrained(M,vae=vae,torch_dtype=torch.float16 if T4 else torch.bfloat16)
pipe.to('cuda') if VR>35 else pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
W,H,N,FPS=480,832,(73 if T4 else 97),24
NEG='blurry, static, deformed, extra legs, extra limbs, missing legs, fused limbs, warped face, text, watermark, flicker, low quality'
S='Stylized 3D animated feature film, smooth natural animation. '
P={'c1':S+'The dog sits by the door, its ears perk up, it tilts its head, looks at the door, then slowly lowers its head to the floor, tail stops wagging. Slow camera push in.',
'c2':S+'The man gently strokes the dog\'s head, the dog leans into his hand and wags its tail, the man smiles sadly. Gentle camera move.',
'c3':S+'The dog runs along the street with a natural gallop, four legs cycling, ears bouncing, small dust from the paws. The camera tracks beside the dog.'}
sheets=[]
for k,p in P.items():
    t=time.time(); im=Image.open(f'/content/cenas/{k}.png').convert('RGB').resize((W,H),Image.LANCZOS)
    fr=pipe(image=im,prompt=p,negative_prompt=NEG,height=H,width=W,num_frames=N,guidance_scale=5.0,num_inference_steps=20 if T4 else 30,generator=torch.Generator('cuda').manual_seed(7),output_type='pil').frames[0]
    export_to_video(fr,f'/content/cenas/{k}.mp4',fps=FPS); print(k,len(fr),'quadros',round(time.time()-t),'s',flush=True)
    s=Image.new('RGB',(6*160,277))
    for j in range(6): s.paste(fr[j*(len(fr)-1)//5].resize((160,277)),(j*160,0))
    s.save(f'/content/cenas/{k}_folha.jpg'); sheets.append(s)
a=Image.new('RGB',(960,277*len(sheets)))
for i,s in enumerate(sheets): a.paste(s,(0,277*i))
a.save('/content/cenas/folha_video.jpg')
open('/content/l.txt','w').write(''.join(f"file '/content/cenas/{k}.mp4'\n" for k in P))
subprocess.check_call('ffmpeg -v error -y -f concat -safe 0 -i /content/l.txt -vf scale=720:1248:flags=lanczos -c:v libx264 -crf 20 -pix_fmt yuv420p /content/cenas/teste.mp4',shell=True)
print('VRAM pico',round(torch.cuda.max_memory_allocated()/2**30,1),'GB; total',round(time.time()-t0),'s')
# voz + juncao final
import gc,json
del pipe,vae;gc.collect();torch.cuda.empty_cache()
r=subprocess.run('pip -q install uv && uv venv -q --python 3.12 /content/q && uv pip install -q --python /content/q/bin/python qwen-tts soundfile && /content/q/bin/python -u /content/v/colab/voz.py',shell=True,capture_output=True,text=True)
print(r.stdout[-600:],r.stderr[-900:] if r.returncode else '',flush=True)
if r.returncode==0:
    d=lambda f:float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f]))
    a,b=d('/content/cenas/voz.wav')+.6,d('/content/cenas/teste.mp4')
    subprocess.check_call(f'ffmpeg -v error -y -i /content/cenas/teste.mp4 -i /content/cenas/voz.wav -filter_complex "[0:v]setpts=PTS*{max(1,a/b):.4f},fps=24[v];[1:a]loudnorm=I=-16:TP=-1.5,apad=pad_dur=.6[a]" -map "[v]" -map "[a]" -shortest -c:v libx264 -crf 24 -pix_fmt yuv420p -c:a aac -b:a 160k /content/cenas/final.mp4',shell=True)
    import shutil;shutil.copy('/content/cenas/final.mp4','/content/cenas/teste.mp4')
print('TOTAL',round(time.time()-t0),'s; arquivo',round(__import__('os').path.getsize('/content/cenas/teste.mp4')/1e6,1),'MB')

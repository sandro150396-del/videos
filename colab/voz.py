# Narracao com Qwen3-TTS VoiceDesign (Apache 2.0). Roda em ambiente separado.
import torch,soundfile as sf,time
from qwen_tts import Qwen3TTSModel
t=time.time();m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign',device_map='cuda:0',dtype=torch.float32 if torch.cuda.get_device_properties(0).total_memory<20e9 else torch.bfloat16)
torch.manual_seed(7)
w,sr=m.generate_voice_design(text='Essa coleira mostra quanto tempo meu cachorro ainda vai viver. O meu Caramelo marcava noventa mil. Um mês depois, olhei a coleira. Sete. Não era a festa que gastava. Era a espera.',language='Portuguese',instruct='Narrador brasileiro, homem de uns 45 anos, sotaque do Brasil, voz grave, encorpada e quente, bem humana. Começa calmo e carinhoso, fica preocupado no meio, quase sussurra a palavra Sete e termina emocionado, com pausas naturais.')
sf.write('/content/cenas/voz.wav',w[0],sr);print('voz',round(len(w[0])/sr,1),'s de audio em',round(time.time()-t),'s',flush=True)

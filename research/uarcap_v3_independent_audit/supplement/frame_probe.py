"""Exercise only the frozen TSV loader's routing and pre-transform steps using synthetic RGB PNGs."""
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import ast,base64,hashlib,io,json,sys
import numpy as np
file=Path(sys.argv[1])/'evcap_external/dataset/msrvtt/vision_language_tsv.py'
b=file.read_bytes()
fingerprint=hashlib.sha256(b).hexdigest()
if fingerprint!='846d53c08867db4a78a9ce9f1e9264ae599d5ac6d6c7e8db53274417fa19ead4':
    raise ValueError('only the inspected 29ec97d blob may be run')
def read_bgr(s):
    with Image.open(io.BytesIO(base64.b64decode(s,validate=True))) as im:
        return np.asarray(im.convert('RGB'))[:,:,::-1]
def fixture(i):
    stream=io.BytesIO()
    Image.new('RGB',(224,224),(i,i,i)).save(stream,format='PNG')
    return base64.b64encode(stream.getvalue()).decode('ascii')
class LastStage:
    def __init__(self,images):
        self.x=np.array([np.asarray(i) for i in images]).transpose(3,0,1,2)
    def permute(self,*dims):return self.x.transpose(*dims)
cls=next(k for k in ast.parse(b).body if isinstance(k,ast.ClassDef) and k.name=='VisionLanguageTSVDataset')
names=['get_row_from_tsv','get_image','get_frames_from_tsv','get_visual_data','apply_augmentations','get_image_cap_index','get_caption_and_timeinfo_wrapper','__getitem__']
keep=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in names]
assert len(keep)==len(names)
ns=dict(np=np,Image=Image,img_from_base64=read_bgr,json=json)
exec(compile(ast.Module(body=keep,type_ignores=[]),str(file),'exec'),ns)
obj=type('LoaderProbe',(),{k:ns[k] for k in names})()
obj.is_composite=False
obj.img_line_list=obj.cap_line_list=[0]
obj.args=SimpleNamespace(debug_speed=False)
obj.image_keys=['test.mp4']
obj.img_res=224
obj.decoder_num_frames=16
obj.is_train=False
obj.raw_video_prcoess=LastStage
obj.cap_tsv=[['test.mp4',json.dumps([dict(caption='synthetic')])]]
results=[]
for count in (16,15,8,1):
    obj.visual_tsv=[['test.mp4','metadata']+[fixture(i) for i in range(1,count+1)]]
    raw,is_video=obj.get_visual_data(0,0,0)
    sample=obj[0]
    frames=sample['image']
    assert frames.shape==(16,3,224,224)
    values=frames[:,0,0,0].tolist()
    assert values==(list(range(1,17)) if count==16 else [count]*16)
    results.append(dict(provided=count,video_route=is_video,raw_frames=len(raw),output_shape=frames.shape,
                        returned_keys=sorted(sample),intensities=values,distinct_frames=len(set(values))))
out=dict(sha256=fingerprint,lines={n.name:n.lineno for n in keep},
    boundary='Real frozen loader methods, valid synthetic RGB PNGs. PIL implements BGR input. Final transform only stacks images. No GPU, no production rows.',results=results)
(Path(__file__).parent/'FRAME_PROBE.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n')
from frame_inventory import inspect
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    ids=Path(tmp)/'ids.txt';tsv=Path(tmp)/'visual.tsv'
    ids.write_bytes(b'a\nb\nc\n')
    def row(k,n):return ('\t'.join([k,'meta']+['x']*n)+'\n').encode()
    tsv.write_bytes(b''.join(row(k,16) for k in 'abc'))
    assert not inspect(tsv,ids)['review']
    tsv.write_bytes(row('a',15)+row('b',16)+row('b',16)+row('d',1))
    actual=inspect(tsv,ids)
    assert actual['review'] and actual['counts']['single_image_branch']==2
    assert all(actual['counts'][k]==1 for k in ['duplicate_id','unknown_id','missing_ids'])
print([(t['provided'],t['distinct_frames']) for t in results],'inventory PASS')

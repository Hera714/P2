import json, os
root='/autodl-fs/data/data/IN-WM/runs/week3'
train=json.load(open(root+'/dino_train_manifest.json'))
val=json.load(open(root+'/dino_val_manifest.json'))
for doc in (train,val):
    for ep in doc['episodes']:
        ep['source'] = 'pusht_noise/'+doc['split']+'/'+ep['video']
        ep['hash'] = {'algorithm':'sha256','scope':'episode video file','value':ep['video_sha256']}
dino={'dataset':'DINO-WM pusht_noise','source_archive_sha256':train['source_archive_sha256'],
      'hash_scope_note':'Episode hash covers video only; source archive hash covers the original archive including metadata and actions.',
      'splits':{'train':train,'val':val}}
lewm=json.load(open(root+'/lewm_manifest.json'))
for ep in lewm['episodes']:
    ep['source']=lewm['source_file']
    ep['hash']={'algorithm':'sha256','scope':'whole HDF5 source file, not individual episode',
                'value':lewm['source_sha256']}
lewm['hash_scope_note']='HDF5 is a shared file. Each episode is located by its offset and length; hash covers the whole source file, not independent episode bytes.'
for name,doc in [('dino_wm',dino),('lewm',lewm)]:
    folder=root+'/manifests/'+name
    os.makedirs(folder,exist_ok=True)
    with open(folder+'/manifest.json','w') as f:json.dump(doc,f,separators=(',',':'))
    print(name, folder+'/manifest.json')

import numpy as np, tensorflow as tf, time, json, sys
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
d=np.load('data/chest_xray_400_128.npz'); X=d['X'].astype('float32')[...,None]/255; y=d['y']
e=np.load('kaggle_test_624_128.npz'); Xe=e['X'].astype('float32')[...,None]/255; ye=e['y']
Xtr,Xt,ytr,yt=train_test_split(X,y,test_size=0.3,stratify=y,random_state=42)
Xv,Xte,yv,yte=train_test_split(Xt,yt,test_size=0.5,stratify=yt,random_state=42)
def metr(m,Xs,ys):
    p=(m.predict(Xs,verbose=0).ravel()>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(ys,p,labels=[0,1]).ravel()
    return dict(acc=round((tp+tn)/len(ys),4),rec=round(tp/(tp+fn),4),spec=round(tn/(tn+fp),4))
def run(name,bn=False,aug='normal',gap=False,seed=42):
    tf.keras.utils.set_random_seed(seed)
    A={'none':[],'normal':[layers.RandomRotation(0.05),layers.RandomZoom(0.1),layers.RandomTranslation(0.05,0.05),layers.RandomContrast(0.1)],
       'strong':[layers.RandomRotation(0.08),layers.RandomZoom(0.15),layers.RandomTranslation(0.08,0.08),layers.RandomContrast(0.3),layers.RandomBrightness(0.15,value_range=(0,1))]}[aug]
    augm=keras.Sequential(A) if A else None
    ds=tf.data.Dataset.from_tensor_slices((Xtr,ytr)).shuffle(280,seed=seed).batch(16)
    if augm: ds=ds.map(lambda a,b:(augm(a,training=True),b))
    L=[layers.Input((128,128,1))]
    for f in [32,64,128]:
        L.append(layers.Conv2D(f,3,padding='same',activation='relu'))
        if bn: L.append(layers.BatchNormalization())
        L.append(layers.MaxPooling2D())
    L+=[layers.GlobalAveragePooling2D() if gap else layers.Flatten(),layers.Dropout(0.5),layers.Dense(128,activation='relu'),layers.Dense(1,activation='sigmoid')]
    m=keras.Sequential(L); m.compile(optimizer=keras.optimizers.Adam(1e-3),loss='binary_crossentropy',metrics=['accuracy'])
    t=time.time()
    h=m.fit(ds,validation_data=(Xv,yv),epochs=40 if gap else 25,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=6 if gap else 5,restore_best_weights=True)],verbose=0)
    r=dict(name=name,params=m.count_params(),epochs=len(h.history['loss']),sec=round(time.time()-t),val_loss=round(min(h.history['val_loss']),4),
           test=metr(m,Xte,yte),kaggle_test=metr(m,Xe,ye))
    print(json.dumps(r),flush=True); m.save(f'exp_{name}.keras')
for args in [('A_baseline',{}),('B_batchnorm',dict(bn=True)),('C_no_aug',dict(aug='none')),('D_strong_aug',dict(aug='strong')),('E_gap',dict(gap=True)),('F_gap_strong',dict(gap=True,aug='strong'))]:
    run(args[0],**args[1])

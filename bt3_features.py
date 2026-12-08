import csv
import wave
import librosa
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.metrics import confusion_matrix
Pks=[]
def read_wav(pth):
	with wave.open(pth,'rb') as wf:
		sr=wf.getframerate()
		ch=wf.getnchannels()
		sw=wf.getsampwidth()
		buf=wf.readframes(wf.getnframes())
	dt=np.int16 if sw==2 else np.int32
	Sig=np.frombuffer(buf,dtype=dt).astype(np.float64)
	if ch>1: Sig=Sig.reshape(-1,ch).mean(axis=1)
	mx=np.max(np.abs(Sig))
	if mx>0: Sig=Sig/mx
	return Sig,sr
def get_ste(Sig,sr,win_sec=0.025,hop_sec=0.010):
	fl=int(round(sr*win_sec))
	hs=int(round(sr*hop_sec))
	nf=max(1,(len(Sig)-fl)//hs+1)
	Ste=np.zeros(nf)
	for i in range(nf):
		st=i*hs
		Frm=Sig[st:st+fl]
		Ste[i]=np.sum(Frm*Frm)
	mn=np.min(Ste)
	mx=np.max(Ste)
	if mx-mn>1e-12: return (Ste-mn)/(mx-mn),fl,hs
	return np.zeros_like(Ste),fl,hs
def hist_thr(Ste,nb=60,w_val=6.0):
	global Pks
	Pks.clear()
	H,Edg=np.histogram(Ste,bins=nb,range=(0.0,1.0))
	Ker=np.ones(3)/3.0
	Hs=np.convolve(H,Ker,mode='same')
	Cen=0.5*(Edg[:-1]+Edg[1:])
	for i in range(1,len(Hs)-1):
		if Hs[i]>=Hs[i-1] and Hs[i]>=Hs[i+1] and Hs[i]>0: Pks.append((Hs[i],Cen[i]))
	if len(Pks)>=2:
		Pks.sort(key=lambda x:x[1])
		m1=Pks[0][1]
		Pks_hi=sorted(Pks[1:],key=lambda x:x[0],reverse=True)
		m2=Pks_hi[0][1]
		if m2>m1: return (w_val*m1+m2)/(w_val+1.0)
	Ed=np.concatenate([Ste[:3],Ste[-3:]])
	return float(np.clip(np.mean(Ed)+3.0*np.std(Ed),0.01,0.15))
def seg_sp(Sig,sr,hop_sec=0.010,min_sil=0.30,w_val=6.0):
	Ste,fl,hs=get_ste(Sig,sr,0.025,hop_sec)
	thr=hist_thr(Ste,60,w_val)
	Msk=(Ste>=thr).astype(int)
	if np.sum(Msk)==0: return 0,len(Sig),0,len(Ste)-1,Ste,thr
	Idx=np.where(Msk==1)[0]
	f0,f1=int(Idx[0]),int(Idx[-1])
	mg=int(round(min_sil/hop_sec))
	i=f0
	while i<=f1:
		if Msk[i]==0:
			j=i
			while j<=f1 and Msk[j]==0: j+=1
			if j-i<mg: Msk[i:j]=1
			i=j
		else:
			i+=1
	Idx=np.where(Msk==1)[0]
	f0,f1=int(Idx[0]),int(Idx[-1])
	s0=max(0,f0*hs)
	s1=min(len(Sig),f1*hs+fl)
	return s0,s1,f0,f1,Ste,thr
def get_mf(Sig,sr,n_mf=39,cmn=False,n_ft=512,w_val=6.0):
	s0,s1,_,_,_,_=seg_sp(Sig,sr,0.010,0.30,w_val)
	Seg=Sig[s0:s1]
	fl=int(round(0.025*sr))
	hs=int(round(0.010*sr))
	if len(Seg)<fl: Seg=np.pad(Seg,(0,fl-len(Seg)))
	M=librosa.feature.mfcc(y=Seg,sr=sr,n_mfcc=13,n_fft=n_ft,hop_length=hs,win_length=fl)
	if cmn: M=M-np.mean(M,axis=1,keepdims=True)
	if n_mf==13: return M.T
	nf=M.shape[1]
	wd=min(9,nf if nf%2==1 else nf-1)
	if wd<3:
		Pd=np.pad(M,((0,0),(0,3-nf)),mode='edge')
		wd=3
	else:
		Pd=M
	D1=librosa.feature.delta(Pd,width=wd,order=1)[:,:nf]
	if n_mf==26: return np.vstack([M,D1]).T
	D2=librosa.feature.delta(Pd,width=wd,order=2)[:,:nf]
	return np.vstack([M,D1,D2]).T
def save_csv(Rows_lst,Hdr_lst,out_pth):
	with open(out_pth,'w',newline='',encoding='utf-8-sig') as f:
		Wr=csv.writer(f)
		Wr.writerow(Hdr_lst)
		Wr.writerows(Rows_lst)
def save_cm(Y_tr,Y_pr,Cls_lst,ttl,out_pth,hl_flg=True):
	Cm=confusion_matrix(Y_tr,Y_pr,labels=Cls_lst)
	Fig,Ax=plt.subplots(figsize=(7.5,6.2))
	Im=Ax.imshow(Cm,cmap='Blues')
	Fig.colorbar(Im,ax=Ax,fraction=0.046,pad=0.04)
	Ax.set_xticks(range(len(Cls_lst)))
	Ax.set_yticks(range(len(Cls_lst)))
	Ax.set_xticklabels([f'/{c}/' for c in Cls_lst],fontsize=10)
	Ax.set_yticklabels([f'/{c}/' for c in Cls_lst],fontsize=10)
	Ax.set_xlabel('Nhãn dự đoán',fontsize=11,fontweight='bold')
	Ax.set_ylabel('Nhãn đúng',fontsize=11,fontweight='bold')
	Ax.set_title(ttl,fontsize=12,fontweight='bold',pad=12)
	mx_val=Cm.max() if Cm.size else 1
	for i in range(len(Cls_lst)):
		for j in range(len(Cls_lst)):
			clr='white' if Cm[i,j]>0.55*mx_val else '#111827'
			Ax.text(j,i,str(Cm[i,j]),ha='center',va='center',color=clr,fontsize=11,fontweight='bold')
	if hl_flg and len(Cls_lst)>1:
		Diag=np.diag(Cm)
		Tot_row=Cm.sum(axis=1)
		Err_row=Tot_row-Diag
		i_ok=int(np.argmax(Diag))
		i_err=int(np.argmax(Err_row))
		Ax.add_patch(patches.Rectangle((i_ok-0.48,i_ok-0.48),0.96,0.96,fill=False,edgecolor='#16A34A',linewidth=3.0,label=f'Đúng nhiều nhất: /{Cls_lst[i_ok]}/ ({Diag[i_ok]}/{Tot_row[i_ok]})'))
		Ax.add_patch(patches.Rectangle((-0.48,i_err-0.48),len(Cls_lst)-0.04,0.96,fill=False,edgecolor='#DC2626',linewidth=2.5,linestyle='--',label=f'Sai nhiều nhất: /{Cls_lst[i_err]}/ ({Err_row[i_err]}/{Tot_row[i_err]})'))
		Ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=2,frameon=True,fontsize=9)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
	return Cm

import os
import csv
import wave
import librosa
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from docx import Document
from sklearn.metrics import confusion_matrix
Pks=[]
Lbl_dic={}
Phon_map={
	1:4,2:4,3:5,4:5,5:5,6:6,7:4,8:6,9:5,10:5,11:5,12:6,13:5,14:5,15:5,16:4,
	17:5,18:4,19:5,20:5,21:5,22:5,23:5,24:6,25:6,26:5,27:5,28:5,29:5,30:5,31:4,32:5,
	33:6,34:4,35:5,36:5,37:5,38:5,39:5,40:4,41:5,42:5,43:5,44:5,45:5,46:5,
	47:3,48:3,49:3,50:3,51:3,52:7
}
def get_nst(st_key,wid):
	if str(st_key)=='phon': return Phon_map[wid]
	return int(st_key)
def load_lbl(doc_pth):
	global Lbl_dic
	Lbl_dic.clear()
	Doc=Document(doc_pth)
	Tbl=Doc.tables[0]
	Prs=[(0,1),(3,4),(6,7),(9,10)]
	for Row in Tbl.rows:
		Cels=[c.text.strip() for c in Row.cells]
		for ic,il in Prs:
			cd=Cels[ic]
			if cd.startswith('VC'): Lbl_dic[int(cd[2:])]=Cels[il]
	return dict(Lbl_dic)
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
def hist_thr(Ste,nb=60,w_val=10.0):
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
def seg_sp(Sig,sr,hop_sec=0.010,min_sil=0.25,w_val=10.0,pad=2):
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
	f0=max(0,int(Idx[0])-pad)
	f1=min(len(Ste)-1,int(Idx[-1])+pad)
	s0=max(0,f0*hs)
	s1=min(len(Sig),f1*hs+fl)
	return s0,s1,f0,f1,Ste,thr
def get_mf(Sig,sr,n_mf=39,cmn=True,n_ft=512,w_val=10.0,pad=2,pre_val=0.97):
	s0,s1,_,_,_,_=seg_sp(Sig,sr,0.010,0.25,w_val,pad)
	Seg=Sig[s0:s1].copy()
	rms=np.sqrt(np.mean(Seg*Seg))
	if rms>1e-8: Seg=Seg/rms*0.1
	if pre_val>0: Seg=np.append(Seg[0],Seg[1:]-pre_val*Seg[:-1])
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
def load_dat(dat_dir,n_mf=39):
	X_all,Y_all,G_all,Fn_all=[],[],[],[]
	for sp in sorted(os.listdir(dat_dir)):
		sp_dir=os.path.join(dat_dir,sp)
		if not os.path.isdir(sp_dir): continue
		for fn in sorted(os.listdir(sp_dir)):
			if not fn.endswith('.wav'): continue
			wid=int(os.path.splitext(fn)[0][len(sp):])
			Sig,sr=read_wav(os.path.join(sp_dir,fn))
			X_all.append(get_mf(Sig,sr,n_mf=n_mf,cmn=True))
			Y_all.append(wid)
			G_all.append(sp)
			Fn_all.append(f'{sp}/{fn}')
	return X_all,np.array(Y_all),np.array(G_all),Fn_all
def save_csv(Rows_lst,Hdr_lst,out_pth):
	with open(out_pth,'w',newline='',encoding='utf-8-sig') as f:
		Wr=csv.writer(f)
		Wr.writerow(Hdr_lst)
		Wr.writerows(Rows_lst)
def save_cm(Y_tr,Y_pr,Idx_lst,Lbl_dic,ttl,out_pth,hl_flg=True):
	Cm=confusion_matrix(Y_tr,Y_pr,labels=Idx_lst)
	Nms=[f'{w:02d} {Lbl_dic.get(w,str(w))}' for w in Idx_lst]
	n=len(Idx_lst)
	Fig,Ax=plt.subplots(figsize=(18,15.5))
	Im=Ax.imshow(Cm,interpolation='nearest',cmap=plt.cm.Blues,vmin=0,vmax=max(1,int(np.max(Cm))))
	Fig.colorbar(Im,ax=Ax,fraction=0.025,pad=0.02)
	Ax.set(xticks=np.arange(n),yticks=np.arange(n))
	Ax.set_xticklabels(Nms,rotation=90,fontsize=7.5)
	Ax.set_yticklabels(Nms,fontsize=7.5)
	Ax.set_xlabel('Nhãn dự đoán',fontsize=11,fontweight='bold')
	Ax.set_ylabel('Nhãn đúng',fontsize=11,fontweight='bold')
	Ax.set_title(ttl,fontsize=13,fontweight='bold',pad=12)
	th=Cm.max()/2.0 if Cm.max()>0 else 1.0
	for i in range(n):
		for j in range(n):
			v=Cm[i,j]
			if v==0: continue
			cl='white' if v>th else '#111827'
			if i!=j: cl='#dc2626'
			Ax.text(j,i,str(v),ha='center',va='center',color=cl,fontsize=7,fontweight='bold')
	if hl_flg:
		Row_tot=Cm.sum(axis=1)
		Dg=np.diag(Cm)
		Err=Row_tot-Dg
		ib=int(np.argmax(Dg))
		iw=int(np.argmax(Err))
		Ax.add_patch(patches.Rectangle((ib-0.48,ib-0.48),0.96,0.96,fill=False,edgecolor='#16a34a',lw=2.5))
		Ax.add_patch(patches.Rectangle((-0.48,iw-0.48),n-0.04,0.96,fill=False,edgecolor='#dc2626',lw=2.0,ls='--'))
		Hnd=[
			patches.Patch(facecolor='none',edgecolor='#16a34a',lw=2.5,label=f'Đúng cao nhất: {Nms[ib]} ({Dg[ib]}/{Row_tot[ib]})'),
			patches.Patch(facecolor='none',edgecolor='#dc2626',lw=2.0,ls='--',label=f'Sai nhiều nhất: {Nms[iw]} ({Err[iw]}/{Row_tot[iw]})')
		]
		Ax.legend(handles=Hnd,loc='upper center',bbox_to_anchor=(0.5,-0.08),ncol=2,fontsize=10)
	plt.tight_layout()
	plt.savefig(out_pth,dpi=180,bbox_inches='tight')
	plt.close(Fig)
	return Cm

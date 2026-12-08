import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from bt3_features import read_wav,seg_sp,get_mf,save_csv,save_cm
Vow=['a','e','i','o','u']
Rows_lst=[]
Y_tr=[]
Y_pr=[]
Ts_lst=[]
def plot_vit(Smp_lst,Mod_dic,n_mf,n_st,out_pth):
	Fig,Axs=plt.subplots(len(Smp_lst),2,figsize=(13.5,2.6*len(Smp_lst)),gridspec_kw={'width_ratios':[1.2,1.0]})
	for row_i,Smp in enumerate(Smp_lst):
		sp,v_tr,v_pr,Seg,sr,X=Smp
		_,St_seq=Mod_dic[v_pr].decode(X)
		Ax_l=Axs[row_i,0]
		Ax_l.imshow(X[:,:min(13,n_mf)].T,aspect='auto',origin='lower',cmap='viridis')
		Ax_l.set_title(f'Mẫu {row_i+1}: {sp}/{v_tr}.wav | Dự đoán: /{v_pr}/ ({"Đúng" if v_tr==v_pr else "Sai"})',fontsize=10,fontweight='bold')
		Ax_l.set_ylabel('MFCC idx')
		if row_i==len(Smp_lst)-1: Ax_l.set_xlabel('Chỉ số khung (10 ms/khung)')
		Ax_r=Axs[row_i,1]
		Fr=np.arange(len(St_seq))
		Ax_r.step(Fr,St_seq,where='mid',linewidth=2.2,color='#DC2626')
		Ax_r.fill_between(Fr,St_seq,step='mid',alpha=0.18,color='#EF4444')
		Ax_r.set_yticks(range(n_st))
		Ax_r.set_yticklabels([f'S{s}' for s in range(n_st)])
		Ax_r.set_ylim(-0.3,n_st-0.7)
		Ax_r.set_title(f'Chuỗi trạng thái Viterbi: {St_seq.tolist()[:12]}...',fontsize=9.5)
		Ax_r.grid(True,alpha=0.25)
		if row_i==len(Smp_lst)-1: Ax_r.set_xlabel('Chỉ số khung')
	Fig.suptitle('Trực quan hóa chuỗi trạng thái tối ưu Viterbi trên 5 mẫu ngẫu nhiên trong tập kiểm thử',fontsize=12.5,fontweight='bold',y=1.01)
	plt.tight_layout()
	Fig.savefig(out_pth,dpi=200,bbox_inches='tight')
	plt.close(Fig)
def main():
	global Rows_lst,Y_tr,Y_pr,Ts_lst
	Base=os.path.dirname(os.path.abspath(__file__))
	ts_dir=os.path.join(Base,'datasets','Dataset_vowels','NguyenAmKiemThu-16k')
	out_dir=os.path.join(Base,'outputs')
	os.makedirs(out_dir,exist_ok=True)
	pkl_pth=os.path.join(Base,'models','bt3_best_model.pkl')
	with open(pkl_pth,'rb') as f: Pkg=pickle.load(f)
	Mod_dic=Pkg['models']
	Cfg=Pkg['best_cfg']
	n_mf=Cfg['n_mfcc']
	n_st=Cfg['n_states']
	n_mx=Cfg['n_mixes']
	Rows_lst.clear()
	Y_tr.clear()
	Y_pr.clear()
	Ts_lst.clear()
	for sp in sorted(os.listdir(ts_dir)):
		sp_dir=os.path.join(ts_dir,sp)
		if not os.path.isdir(sp_dir): continue
		for v in Vow:
			fp=os.path.join(sp_dir,f'{v}.wav')
			if not os.path.isfile(fp): continue
			Sig,sr=read_wav(fp)
			s0,s1,_,_,_,_=seg_sp(Sig,sr)
			Seg=Sig[s0:s1]
			X=get_mf(Sig,sr,n_mf=n_mf,cmn=False)
			Sc={k:Mod_dic[k].score(X) for k in Vow}
			pr=max(Sc,key=Sc.get)
			ok=1 if pr==v else 0
			Y_tr.append(v)
			Y_pr.append(pr)
			Ts_lst.append((sp,v,pr,Seg,sr,X))
			Rows_lst.append([sp,f'{v}.wav',f'/{v}/',f'/{pr}/','Đúng' if ok else 'Sai']+[f'{Sc[k]:.2f}' for k in Vow])
	acc=100.0*np.mean(np.array(Y_tr)==np.array(Y_pr))
	print(f'BT3 Optimal Config: N_MFCC={n_mf}, nStates={n_st}, nMixes={n_mx}')
	print(f'Test Accuracy: {acc:.2f}% ({sum(a==b for a,b in zip(Y_tr,Y_pr))}/{len(Y_tr)})')
	save_csv(Rows_lst,['Speaker','File','True','Pred','Result','LL_a','LL_e','LL_i','LL_o','LL_u'],os.path.join(out_dir,'bt3_test_predictions.csv'))
	Cm=save_cm(Y_tr,Y_pr,Vow,f'Ma trận nhầm lẫn Bài 3 (N_MFCC={n_mf}, nStates={n_st}, nMixes={n_mx}, Acc={acc:.2f}%)',os.path.join(out_dir,'bt3_confusion_matrix.png'),hl_flg=True)
	print('Confusion Matrix:\n',Cm)
	Rng=np.random.default_rng(42)
	Pick_idx=sorted(Rng.choice(len(Ts_lst),size=5,replace=False).tolist())
	Smp_lst=[Ts_lst[i] for i in Pick_idx]
	print('5 random Viterbi test samples:')
	for Smp in Smp_lst:
		sp,v_tr,v_pr,_,_,X=Smp
		_,St_seq=Mod_dic[v_pr].decode(X)
		print(f'  {sp}/{v_tr}.wav -> pred=/{v_pr}/, states={St_seq.tolist()}')
	plot_vit(Smp_lst,Mod_dic,n_mf,n_st,os.path.join(out_dir,'bt3_viterbi_5samples.png'))
if __name__=='__main__':
	main()

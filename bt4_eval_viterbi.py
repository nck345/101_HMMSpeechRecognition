import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from bt4_features import read_wav,get_mf,load_dat,save_csv,save_cm
Idx_lst=list(range(1,53))
def plot_vit(Smp_lst,Mod_dic,Lbl_dic,out_pth):
	n_sp=len(Smp_lst)
	Fig,Axes=plt.subplots(n_sp,2,figsize=(14.5,2.75*n_sp))
	if n_sp==1: Axes=np.array([Axes])
	for idx,(fn,yt,yp,X_mf) in enumerate(Smp_lst):
		Mod=Mod_dic[yp]
		ll,St=Mod.decode(X_mf)
		nst=Mod.n_components
		Ax0=Axes[idx,0]
		Ax1=Axes[idx,1]
		Ax0.imshow(X_mf[:,:13].T,origin='lower',aspect='auto',cmap='viridis')
		st_str='Đúng' if yt==yp else 'Sai'
		Ax0.set_title(f'Mẫu {idx+1}: {fn} | Đúng: {Lbl_dic[yt]} | Dự đoán: {Lbl_dic[yp]} ({st_str})',fontsize=10,fontweight='bold')
		Ax0.set_ylabel('MFCC idx',fontsize=9)
		T=np.arange(len(St))
		Ax1.step(T,St,where='mid',lw=2.3,color='#dc2626')
		Ax1.fill_between(T,St,step='mid',alpha=0.14,color='#dc2626')
		Ax1.set_yticks(range(nst))
		Ax1.set_yticklabels([f'S{k}' for k in range(nst)],fontsize=9)
		Ax1.set_ylim(-0.4,nst-0.6)
		Ax1.set_xlim(-0.5,len(St)-0.5)
		Ax1.grid(True,alpha=0.3)
		Prv=','.join(str(int(s)) for s in St[:14])
		Ax1.set_title(f'Viterbi ({nst} states, LL={ll:.1f}): [{Prv}...]',fontsize=9.5)
		if idx==n_sp-1:
			Ax0.set_xlabel('Chỉ số khung (10 ms/khung)',fontsize=9.5)
			Ax1.set_xlabel('Chỉ số khung (10 ms/khung)',fontsize=9.5)
	Fig.suptitle('Trực quan hóa chuỗi trạng thái tối ưu Viterbi trên 5 mẫu ngẫu nhiên Bài 4',fontsize=13,fontweight='bold')
	plt.tight_layout()
	plt.savefig(out_pth,dpi=180,bbox_inches='tight')
	plt.close(Fig)
def eval_dir(dat_dir,Mod_dic,Lbl_dic,tag,out_dir,n_st,n_mx,Fn_flt=None,seed=42):
	X_all,Y_all,G_all,Fn_all=load_dat(dat_dir,39)
	if Fn_flt is not None:
		F_set=set(Fn_flt)
		Sel=[i for i,fn in enumerate(Fn_all) if fn in F_set]
		X_all=[X_all[i] for i in Sel]
		Y_all=Y_all[Sel]
		G_all=G_all[Sel]
		Fn_all=[Fn_all[i] for i in Sel]
	Y_pr=[]
	Rows_lst=[]
	Spk_ok,Spk_tot={},{}
	for fn,sp,yt,X in zip(Fn_all,G_all,Y_all,X_all):
		Sc_dic={w:Mod_dic[w].score(X) for w in Idx_lst}
		yp=max(Sc_dic,key=Sc_dic.get)
		Y_pr.append(yp)
		Spk_tot[sp]=Spk_tot.get(sp,0)+1
		if yt==yp: Spk_ok[sp]=Spk_ok.get(sp,0)+1
		Rows_lst.append([sp,fn,int(yt),Lbl_dic[int(yt)],int(yp),Lbl_dic[int(yp)],'Đúng' if yt==yp else 'Sai',f'{Sc_dic[yp]:.2f}'])
	Y_pr=np.array(Y_pr)
	acc=float(np.mean(Y_pr==Y_all)*100.0)
	ok_cnt=int(np.sum(Y_pr==Y_all))
	save_csv(Rows_lst,['Speaker','File','True_ID','True_Word','Pred_ID','Pred_Word','Result','Top_LL'],os.path.join(out_dir,f'bt4_{tag}_predictions.csv'))
	Cm=save_cm(Y_all,Y_pr,Idx_lst,Lbl_dic,f'Ma trận nhầm lẫn Bài 4 ({tag.upper()}, nStates={n_st}, nMixes={n_mx}, Acc={acc:.2f}%)',os.path.join(out_dir,f'bt4_{tag}_confusion_matrix.png'))
	Pairs=[]
	for i,wt in enumerate(Idx_lst):
		for j,wp in enumerate(Idx_lst):
			if i!=j and Cm[i,j]>0: Pairs.append((int(Cm[i,j]),wt,Lbl_dic[wt],wp,Lbl_dic[wp]))
	Pairs.sort(reverse=True)
	save_csv([[c,wt,lt,wp,lp] for c,wt,lt,wp,lp in Pairs[:20]],['Count','True_ID','True_Word','Pred_ID','Pred_Word'],os.path.join(out_dir,f'bt4_{tag}_top_errors.csv'))
	Rng=np.random.default_rng(seed)
	Sel_idx=sorted(Rng.choice(len(Fn_all),size=min(5,len(Fn_all)),replace=False))
	Smp_lst=[(Fn_all[i],int(Y_all[i]),int(Y_pr[i]),X_all[i]) for i in Sel_idx]
	plot_vit(Smp_lst,Mod_dic,Lbl_dic,os.path.join(out_dir,'bt4_viterbi_5samples.png'))
	print(f'BT4 {tag.upper()} Config: N_MFCC=39, nStates={n_st}, nMixes={n_mx}')
	print(f'Accuracy ({tag}): {acc:.2f}% ({ok_cnt}/{len(Y_all)})')
	print('Per-speaker accuracy:',{s:f'{Spk_ok.get(s,0)}/{Spk_tot[s]} ({Spk_ok.get(s,0)/Spk_tot[s]*100:.1f}%)' for s in sorted(Spk_tot)})
	if Pairs: print('Top confused pairs:',[(c,lt,lp) for c,_,lt,_,lp in Pairs[:5]])
	print('5 random Viterbi samples:')
	for fn,yt,yp,X_mf in Smp_lst:
		_,St=Mod_dic[yp].decode(X_mf)
		print(f'  {fn} ({Lbl_dic[yt]}) -> pred={Lbl_dic[yp]}, len={len(St)}, states={St.tolist()}')
def main():
	base_dir=os.path.dirname(os.path.abspath(__file__))
	def_ts=os.path.join(base_dir,'datasets','Dataset_NhanDangTuRoiRac','test')
	Prs=argparse.ArgumentParser()
	Prs.add_argument('--test_dir',default=def_ts)
	Prs.add_argument('--seed',type=int,default=42)
	Arg=Prs.parse_args()
	out_dir=os.path.join(base_dir,'outputs')
	os.makedirs(out_dir,exist_ok=True)
	with open(os.path.join(base_dir,'models','bt4_best_model.pkl'),'rb') as f: Bnd=pickle.load(f)
	Lbl_dic=Bnd['Lbl_dic']
	n_st=Bnd['n_st']
	n_mx=Bnd['n_mx']
	if os.path.isdir(Arg.test_dir):
		eval_dir(Arg.test_dir,Bnd['Mod_dic'],Lbl_dic,'test',out_dir,n_st,n_mx,None,Arg.seed)
	else:
		tr_dir=os.path.join(base_dir,'datasets','Dataset_NhanDangTuRoiRac','train')
		eval_dir(tr_dir,Bnd['F0_dic'],Lbl_dic,'val_fold0',out_dir,n_st,n_mx,Bnd['Va0_fn'],Arg.seed)
if __name__=='__main__': main()

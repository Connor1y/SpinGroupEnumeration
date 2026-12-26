exportchars(G)={
 my(C=galoisconjclasses(G), n=#G, m=#C, res=galoischartable(G), T=res[1], e=res[2], f=polcyclo(e,'y), d=poldegree(f), z=Mod('y,f), A=subst(T,'y,z), cls=vector(n), sizes=vector(m,i,#C[i]), invcls=vector(m));
 for(i=1,m,for(j=1,#C[i],cls[C[i][j][1]]=i));
 for(i=1,m,invcls[i]=cls[(C[i][1]^(-1))[1]]);
 my(Abar=matrix(m,m,i,j,A[invcls[i],j]));
 if(A~*matdiagonal(sizes)*Abar!=n*matid(m),error("nonorthogonal character table"));
 if(sum(j=1,m,T[1,j]^2)!=n,error("character dimensions"));
 my(fs=vector(m,j,lift(sum(i=1,m,sizes[i]*A[cls[C[i][1][C[i][1][1]]],j])/n)));
 my(cols=vector(m,j,vector(m,i,vector(d,k,polcoef(T[i,j],k-1,'y)))));
 print([e,cls,fs,cols])
}

def f1_score(p, r): 
    if (p+r) == 0: return 0
    return 2*p*r/(p+r)
"""Exact arithmetic check for the analytic example in theory.md. No training or empirical data."""
from fractions import Fraction as Q
from itertools import product
from math import comb


def check(k, p, a):
    # A group with j successes has two distinct contributions. Scores are y-p.
    odds2 = ((1-p)/p)**2
    diag = moment = mean = Q(0)
    for j in range(1, k):
        prob = comb(k, j)*p**j*(1-p)**(k-j)
        pos = (1-p)*(k-j)*((1-a)/(k-1)+a/(odds2*(j-1)+k-j))
        neg = p*j*((1-a)/(k-1)+a*odds2/(odds2*j+k-j-1))
        diag += prob*(j*pos**2+(k-j)*neg**2)/k**2
        moment += prob*((j*pos+(k-j)*neg)/k)**2
        mean += prob*(j*pos+(k-j)*neg)/k
    mu = p*(1-p)
    assert mean == mu
    # Condition on the k-2 shared peers in two leave-one-out estimators.
    def b(n):
        return (1-a)*n/(k-1)+a*odds2*n/(odds2*n+k-1-n)
    penalty = Q(k-1,k)*sum(comb(k-2,j)*p**j*(1-p)**(k-2-j)*
                           (mu*(b(j+1)-b(j)))**2 for j in range(k-1))
    var = moment-mu**2
    assert var == diag - mu**2/k + penalty
    # Independent calculation over ordered groups, using the actual leave-one-out rule.
    raw = Q(0)
    for group in product((0,1), repeat=k):
        score = [r-p for r in group]
        weights = [x*x for x in score]
        y = Q(0)
        for i, x in enumerate(score):
            peers = [j for j in range(k) if j != i]
            simple = Q(sum(group[j] for j in peers),k-1)
            weighted = sum(weights[j]*group[j] for j in peers) / sum(weights[j] for j in peers)
            y += (group[i] - ((1-a)*simple + a*weighted))*x/k
        raw += p**sum(group)*(1-p)**(k-sum(group))*(y-mu)**2
    assert raw == var
    return diag, var, penalty


if __name__ == '__main__':
    for k in (2, 4, 8):
        p = Q(1,20)
        u, w, mid = [check(k,p,a) for a in (Q(0),Q(1),Q(1,2))]
        if k == 2:
            assert u == w == mid
            continue
        quadratic = 2*(u[1]+w[1]-2*mid[1])
        a = max(Q(0), min(Q(1), (quadratic+u[1]-w[1])/(2*quadratic)))
        target = check(k,p,a)
        if k == 8:
            assert w[0]<u[0] and w[1]>u[1] and target[1]<u[1]
            for label, row in [('uniform',u), ('weighted',w), ('calibrated',target)]:
                print(label, dict(zip(('diagonal','variance','penalty'),map(float,row))))
            print('pilot contrast g', float((w[1]-u[1])/(u[1]+(p*(1-p))**2)))
            print('a*',float(a),'D change',float(w[0]/u[0]-1),'variance change',float(w[1]/u[1]-1))

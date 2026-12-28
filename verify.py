#!/usr/bin/env python3
"""Finite checks for Cubic descent for E8, version 1.0.0.

Run with Python 3.9 or later, without external files or packages.
Coordinates in Euclidean root space are doubled. Algebraic-group
descent and field-theoretic assertions are proved in the paper.
"""
from collections import Counter, deque
from itertools import combinations, product
from math import factorial


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def mul(n, x):
    return tuple(n*a for a in x)


def add(*xs):
    return tuple(map(sum, zip(*xs)))


def linear(cs, vs):
    check(len(cs) == len(vs), "linear combination length")
    return add(*(mul(c, v) for c, v in zip(cs, vs)))


def unit(i, n=8):
    return tuple(2*int(i == j) for j in range(1, n+1))


def quotient(a, b):
    q, r = divmod(a, b)
    check(r == 0, "inexact division")
    return q


def pairing(x, a):
    return quotient(2*dot(x, a), dot(a, a))


def refl(x, a):
    return add(x, mul(-pairing(x, a), a))


def orbit(seeds, generators):
    seen = set(seeds)
    todo = deque(seen)
    while todo:
        x = todo.popleft()
        for f in generators:
            y = f(x)
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return seen


def subsystem(simple):
    return orbit(simple, [lambda x, a=a: refl(x, a) for a in simple])


def determinant(a):
    m = [list(row) for row in a]
    # Fraction-free elimination. All matrices here are positive definite.
    last = 1
    for i in range(len(m)-1):
        pivot = m[i][i]
        check(pivot > 0, "nonpositive minor")
        for j in range(i+1, len(m)):
            for k in range(i+1, len(m)):
                m[j][k] = quotient(pivot*m[j][k] - m[j][i]*m[i][k], last)
        last = pivot
    return m[-1][-1]


def cartan(simple):
    return [[pairing(a, b) for b in simple] for a in simple]


e = {i: unit(i) for i in range(1, 9)}
a = {1: (1, -1, -1, -1, -1, -1, -1, 1), 2: add(e[1], e[2])}
for j in range(3, 9):
    a[j] = add(e[j-1], mul(-1, e[j-2]))
a[0] = mul(-1, add(e[7], e[8]))


def roots(*labels):
    return tuple(a[j] for j in labels)


E8 = roots(*range(1, 9))
E7 = E8[:7]
D8 = roots(0, 2, 3, 4, 5, 6, 7, 8)
E6 = E8[:6]
A2 = roots(8, 0)
A4L, A4R = roots(1, 3, 4, 2), roots(6, 7, 8, 0)
neg6 = linear((-1, -2, -2, -3, -2, -1), E6)
FOUR = (A2, roots(1, 3), (a[2], neg6), roots(5, 6))


def inner(x, y):
    return quotient(dot(x, y), 4)


def in_lattice(v, den):
    if any(x % den for x in v):
        return False
    y = [x//den for x in v]
    return all((x-y[0]) % 2 == 0 for x in y) and sum(y) % 4 == 0


def glue(blocks, p):
    weights = [linear(tuple(range(p-1, 0, -1)), block) for block in blocks]
    return {c for c in product(range(p), repeat=len(blocks)) if in_lattice(linear(c, weights), p)}


def check_incidence():
    # Lie brackets over the integers. An integral basis works over every field.
    def matrix_unit(i, j):
        return tuple(int(t == 3*i+j) for t in range(9))

    def bracket(x, y):
        return tuple(sum(x[3*i+k]*y[3*k+j] - y[3*i+k]*x[3*k+j]
                         for k in range(3)) for i in range(3) for j in range(3))

    x, y, z = matrix_unit(0,1), matrix_unit(1,2), matrix_unit(2,0)
    a13, a21, a32 = bracket(x,y), bracket(y,z), bracket(z,x)
    words = (x,y,z,a13,a21,a32)
    check(set(words) == {matrix_unit(i,j) for i in range(3) for j in range(3) if i != j},
          "six off-diagonal directions")
    check(bracket(x,a21) == (1,0,0,0,-1,0,0,0,0), "first trace-zero diagonal")
    check(bracket(y,a32) == (0,0,0,0,1,0,0,0,-1), "second trace-zero diagonal")
    print("Cubic incidence. Integral SL3 bracket basis in every characteristic.")


def bits(x):
    return bin(x).count("1")


def span_binary(generators):
    out = {0}
    for v in generators:
        if v not in out:
            out |= {x ^ v for x in out}
    return frozenset(out)


def check_binary():
    # Pair coordinates as (0,1) and (2,3).
    def q0(x):
        return int(x & 3 == 3) ^ int(x & 12 == 12)

    counts = {b:sum(q0(x) == bits(b & x) % 2 for x in range(16)) for b in range(16)}
    check(Counter(counts.values()) == {6:6, 10:10}, "four-dimensional quadratic forms")
    odd = [b for b in counts if counts[b] == 6]
    check(len(span_binary(x ^ y for x,y in combinations(odd,2))) == 16, "faithful six-set action")
    check((10-1) % 5 != 0, "plus form excludes an irreducible 5-element")
    even = {x for x in range(256) if bits(x) % 2 == 0}
    reps = {min(x,x ^ 255) for x in even}
    check(len(reps) == 64 and sum(bits(x)%4 == 0 for x in reps) == 36, "plus six-space")
    pair_classes = {min(x,x ^ 255) for x in even if bits(x) == 2}
    check(pair_classes <= reps and len(pair_classes) == 28, "distinct pairs")
    check(35*16*9*4*2 == factorial(8), "hyperbolic bases")
    check([next(i for i in range(1,p) if 2**i % p == 1) for p in (5,7)] == [4,3],
          "cyclotomic dimensions over F2")
    # The group of affine maps on F8. Polynomial x^3+x+1.
    mult = tuple(((x << 1) ^ (11 if x & 4 else 0)) for x in range(8))
    translations = [tuple(x ^ v for x in range(8)) for v in (1,2,4)]
    generators = translations + [mult]
    affine = orbit([tuple(range(8))], [lambda p, s=s: tuple(s[i] for i in p) for s in generators])
    check(len(affine) == 56 and len({(p[0],p[1]) for p in affine}) == 56, "sharp 2-transitivity")

    def permute_word(x,p):
        return sum(1 << p[i] for i in range(8) if x & (1 << i))

    words = {sum(1 << i for i in range(8) if bits(i & u) % 2 == v)
             for u,v in product(range(8), range(2))}
    check(len(words) == 16 and Counter(map(bits,words)) == {0:1,4:14,8:1}, "affine code")
    expected = [frozenset(t) for t in ({0}, {0,255}, words, even, range(256))]
    generated = {span_binary(permute_word(x,p) for p in affine) for x in range(256)}
    check(generated == set(expected) and all(x < y for x,y in zip(expected, expected[1:])),
          "all cyclic submodules form this chain, hence so do all submodules")
    planes = [v for v in words if bits(v) == 4]
    check({x & y for x,y in combinations(planes,2) if bits(x & y) == 2} ==
          {v for v in range(256) if bits(v) == 2}, "plane pairs")
    check({x & y & z for x,y,z in combinations(planes,3) if bits(x & y & z) == 1} ==
          {1 << i for i in range(8)}, "plane triples")
    orders = (32*5, 56*16, 56*128)
    check(orders == (160,896,7168), "residual orders")
    print("Necessary orders:", *orders)
    print("Binary refinements, plus six-space and affine code chain of dimensions 0,1,4,7,8.")


def check_geometry():
    phi = subsystem(E8)
    standard = {add(mul(u, e[i]), mul(v, e[j]))
                for i, j in combinations(range(1, 9), 2)
                for u, v in product((-1, 1), repeat=2)}
    standard |= {x for x in product((-1, 1), repeat=8) if sum(x) % 4 == 0}
    check(phi == standard and len(phi) == 240, "E8 roots")
    check(determinant(cartan(E8)) == 1, "unimodularity")
    marks = (2, 3, 4, 6, 5, 4, 3, 2)
    check(linear(marks, E8) == mul(-1, a[0]), "highest root")
    check([i+1 for i, m in enumerate(marks) if m in (2, 5)] == [1, 5, 8],
          "alcove vertices at 2 and 5")
    check(240*126*2**5*factorial(6) == 2**14*3**5*5**2*7, "W order")
    frame = [add(e[i], mul(s, e[i+1])) for i in (1, 3, 5, 7) for s in (-1, 1)]
    check(set(frame) <= phi and all(not dot(x,y) for x,y in combinations(frame, 2)),
          "orthogonal frame")
    for x in E8:
        y = x
        for r in frame:
            y = refl(y, r)
        check(y == mul(-1, x), "longest element")
    for bases, counts, index in (
            ((D8,), (112,), 2), ((E7, roots(0)), (126, 2), 2),
            ((A4L, A4R), (20, 20), 5), (FOUR, (6,)*4, 9)):
        check(determinant(cartan(sum(bases, ()))) == index**2, "subsystem index")
        parts = [subsystem(b) for b in bases]
        check(tuple(map(len, parts)) == counts, "component counts")
        check(all(not dot(x,y) for l,r in combinations(bases,2) for x in l for y in r),
              "orthogonal components")
        union = set().union(*parts)
        check(union <= phi and all(add(x,y) not in phi-union for x,y in combinations(union,2)),
              "subsystem closure")

    psi = subsystem(E6)
    check(neg6 in psi and len(psi) == 72 and determinant(cartan(E6)) == 3, "E6")
    for label, ambient, rank, theta, levi, chain, perp, flag in (
            ("E8", phi, 8, a[0], 126, FOUR[0], psi, 57),
            ("E6", psi, 6, neg6, 30, FOUR[1], subsystem(FOUR[2]) | subsystem(FOUR[3]), 21)):
        check({x for x in ambient if all(not dot(x,y) for y in chain)} == perp,
              "perpendicular roots")
        check(sum(not dot(x,theta) for x in ambient) == levi, "flag Levi")
        check(determinant(cartan(chain)) == 3, "primitive A2")
        normalizer = 8 + rank - 2 + len(perp)
        check((len(ambient)-levi)//2 == flag and
              rank+len(ambient)+9-normalizer == 3*flag, "incidence dimension")
        # The three directions partition the roots outside A2 and its perpendicular.
        triple = (*chain, mul(-1,add(*chain)))
        for x in ambient - perp - subsystem(chain):
            check(sorted(inner(x,y) for y in triple) == [-1,0,1], "root directions")
        print(label, "flag", flag, "normalizer", normalizer, "triple", 3*flag)
    return phi


def check_cyclic(phi, p, chains, code_basis, seeds):
    """Check the scalar kernel, matrix identities and every rotated chain."""
    d = len(code_basis)
    code = {tuple(v % p for v in linear(t,code_basis))
            for t in product(range(p), repeat=d)}
    check(code == glue(chains,p) and len(code) == p**d, "full scalar kernel")
    check({v[:d] for v in code} == set(product(range(p),repeat=d)), "projection")
    for b in chains:
        check(cartan(b) == [[2*(i==j) - (abs(i-j)==1)
                              for i in range(p-1)] for j in range(p-1)], "simple chain")
    # The wrap coefficient for a shift by j is a^(-floor((i+j)/p)).
    for i,j in product(range(p),repeat=2):
        check((i+j)%p-i == j-p*((i+j)//p), "Kummer exponents")
        check(((i+1)%p-i)%p == 1, "commutator exponent")
    partial = [i*(i-p)//2 for i in range(1,p)]
    diag = [0]+partial+[0]
    check([v-u for u,v in zip(diag,diag[1:])] == [j-(p-1)//2 for j in range(p)],
          "centered diagonal")
    clocks = [linear(partial,b) for b in chains]
    lams = [linear(c,clocks) for c in code_basis]

    def rotate(x,j=1):
        for _ in range(j):
            for b in reversed(sum(chains,())):
                x = refl(x,b)
        return x

    lines = []
    for r,h,pairings in seeds:
        check(tuple(inner(r,l) for l in lams) == pairings, "seed pairings")
        cycle = [rotate(r,i*h) for i in range(p)]
        check(set(cycle) <= phi and not any(add(*cycle)), "closed rotation")
        check(rotate(r,p) == r and len(set(cycle)) == p, "cycle length")
        for i,j in product(range(p),repeat=2):
            entry = 2 if i==j else -1 if (i-j)%p in (1,p-1) else 0
            check(inner(cycle[i],cycle[j]) == entry, "affine Gram matrix")
        check(all(inner(x,l)%p == 0 for x in cycle for l in lams), "centralization")
        check(all(not dot(x,y) for x in cycle for b in lines for y in b),
              "new perpendicular chains")
        lines.append(tuple(cycle[:-1]))

    # Stronger check: generate the full set of roots of the joint centralizer.
    central = {x for x in phi if all(inner(x,l)%p == 0 for l in lams)}
    check(central == set().union(*(subsystem(b) for b in lines)), "centralizer roots")
    check(determinant(cartan(sum(lines,()))) == p**(2*d), "new covering degree")
    for x in E8:
        y = x
        for b,(_,h,_) in zip(lines,seeds):
            for _ in range(pow(h,-1,p)):
                for root in reversed(b):
                    y = refl(y, root)
        check(y == rotate(x), "same Weyl shift in the two subsystems")
    print("p =", p, "scalar kernel", len(code), "new subsystem roots", len(central))


def main():
    check_incidence()
    phi = check_geometry()
    check_cyclic(phi, 3, FOUR, ((1,0,1,2),(0,1,2,2)), (
        (add(e[7],mul(-1,e[1])),1,(0,0)), (add(e[5],e[8]),1,(0,0)),
        (add(e[2],e[4]),1,(0,0)), (add(e[3],e[6]),1,(3,3))))
    check_cyclic(phi, 5, (A4L,A4R), ((1,2),), (
        (mul(-1,add(e[1],e[4])),2,(-5,)), (add(e[4],mul(-1,e[1])),1,(5,))))
    check_binary()
    print("PASS (finite calculations only)")


if __name__ == "__main__":
    main()

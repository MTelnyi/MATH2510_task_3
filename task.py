import numpy as np

def unpack(V):
    cols = []

    for j in range(V.shape[1]):
        col = []
        for i in range(V.shape[0]):
            col.append(V[i, j])
        cols.append(col)

    v = np.array(cols)
    return v

def mu(v, u):
    return np.dot(v,u)/(np.dot(u, u))

def GSO(vectors):
    v, u, w = vectors
    v_s = v
    u_s = u - mu(u, v_s)*v_s
    w_s = w - mu(w, u_s)*u_s - mu(w, v_s)*v_s
    return [v_s, u_s, w_s]

def size_condition(v, u):
    if abs(mu(v, u)) <= 0.5:
        return True
    else:
        return False

def Lovasz_condition(v, u, d=3/4):
    if np.dot(v, v) >= ((d - mu(v, u))**2) * (np.dot(u,u)):
        return True
    else:
        return False

def LLL(V, d=3/4):

    v = unpack(V)

    k=1
    v_star = GSO(v)
    while k<=2:
        for j in range(k-1, -1, -1):
            if not size_condition(v[k], v[j]):

                # print(f"{k, j} size condition not verified")
                # print(f"{v[k]} -> {v[k] - round(mu(v[k], v[j]))*v[j]}")

                v[k] = v[k] - round(mu(v[k], v[j]))*v[j]
                v_star = GSO(v)
        if Lovasz_condition(v_star[k], v_star[k-1], d):

            # print(f"Lovasz condition verified, k increased from {k} to {k+1}")
            # print("-" * 40)

            k = k + 1
        else:

            # print(f"Lovasz condition not verified, swapping vectors {k} and {k-1}")
            # if k>=2:
            #     print(f"k value changed from {k} to {max(k - 1, 1)}")
            # print("-" * 40)

            v[[k-1, k]] = v[[k, k-1]]
            v_star = GSO(v)
            k = max(k-1, 1)
    return v.T

def Babai(V, t):

    v = unpack(V)
    a= []


    for i in range(0, t.size):
        a.append(round(np.linalg.solve(V, t)[i]))
    a = np.array(a)

    w = sum(a[j] * v[j] for j in range(0, t.size))
    return w


B = np.array([
        [13, 25, 37],
        [41, 73, 101],
        [59, 107, 152]
])

t = np.array([
    1000,
    500,
    200
])









from visinfo.escalas import linear, logaritmica, marcas, sqrt_area

x = linear((0, 50), (40, 440))                                    # km/L para pixels
y = linear((0, 25), (300, 20))                                    # o eixo y da tela cresce para baixo
print(float(x(12.5)), float(y(12.5)))  # 140.0 160.0
g = logaritmica((1, 1000), (0, 300))
print([round(float(g(v)), 1) for v in (1, 10, 100, 1000)])  # [0.0, 100.0, 200.0, 300.0]
print(marcas(3.82, 19.8), marcas(0, .037), marcas(613, 5140, 6))
# [0.0, 5.0, 10.0, 15.0, 20.0] [0.0, 0.01, 0.02, 0.03, 0.04] [0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0]
r = sqrt_area(100, 30)
print(round(float(r(25)), 2))  # 15.0


import numpy as np
import pandas as pd
from scipy import stats


class BankSimulation:

    def __init__(self, num_cajeros=3, horas_operacion=8, escenario="mixto"):
        self.num_cajeros = num_cajeros
        self.tiempo_simulacion = horas_operacion * 60
        self.escenario = escenario

        self.prob_retiro = 0.7
        self.prob_pago = 0.3

        self.prob_usuario_retiro = [0.23, 0.40, 0.17, 0.20]
        self.prob_usuario_pago = [0.10, 0.20, 0.30, 0.40]

        self.servicio_retiro = [1, 2, 3, 4]
        self.servicio_pago = [3, 3, 5, 7]

        self.llegada_retiro = [1, 2, 3, 3]
        self.llegada_pago = [1, 2, 3, 4]

        self.nombres_usuario = {
            0: "Rapido",
            1: "Normal",
            2: "Lento",
            3: "Muy_Lento"
        }

    def generar_tiempo_exponencial(self, media):
        return np.random.exponential(media)

    def generar_tipo_accion(self):
        return "retiro" if np.random.random() < self.prob_retiro else "pago"

    def generar_tipo_usuario(self, tipo_accion):
        if tipo_accion == "retiro":
            return np.random.choice([0, 1, 2, 3], p=self.prob_usuario_retiro)
        return np.random.choice([0, 1, 2, 3], p=self.prob_usuario_pago)

    def obtener_tiempo_llegada(self, accion, usuario):
        medias = self.llegada_retiro if accion == "retiro" else self.llegada_pago
        return self.generar_tiempo_exponencial(medias[usuario])

    def obtener_tiempo_servicio(self, accion, usuario):
        medias = self.servicio_retiro if accion == "retiro" else self.servicio_pago
        return self.generar_tiempo_exponencial(medias[usuario])

    def cajeros_permitidos(self, accion):
        if self.escenario == "mixto":
            return list(range(self.num_cajeros))
        if self.escenario == "1R_2P":
            return [0] if accion == "retiro" else [1, 2]
        if self.escenario == "2R_1P":
            return [0, 1] if accion == "retiro" else [2]
        return list(range(self.num_cajeros))

    def simular_dia(self, semilla=None):

        if semilla is not None:
            np.random.seed(semilla)

        clientes = []
        eventos = []
        cajeros_ocupados = [0] * self.num_cajeros

        cola_general = []
        cola_retiro = []
        cola_pago = []

        accion = self.generar_tipo_accion()
        usuario = self.generar_tipo_usuario(accion)

        eventos.append((
            self.obtener_tiempo_llegada(accion, usuario),
            "llegada", accion, usuario, None
        ))

        while eventos:

            eventos.sort(key=lambda x: x[0])
            tiempo_actual, tipo_evento, accion, usuario, cajero = eventos.pop(0)

            if tiempo_actual > self.tiempo_simulacion:
                break

            if tipo_evento == "llegada":

                cajero_libre = None

                for c in self.cajeros_permitidos(accion):
                    if cajeros_ocupados[c] == 0:
                        cajero_libre = c
                        break

                if cajero_libre is not None:

                    cajeros_ocupados[cajero_libre] = 1
                    servicio = self.obtener_tiempo_servicio(accion, usuario)

                    eventos.append((
                        tiempo_actual + servicio,
                        "fin", accion, usuario, cajero_libre
                    ))

                    clientes.append({
                        "tipo_accion": accion,
                        "tipo_usuario": self.nombres_usuario[usuario],
                        "tiempo_espera": 0,
                        "tiempo_servicio": servicio,
                        "tiempo_sistema": servicio,
                        "cajero": cajero_libre
                    })

                else:
                    if self.escenario == "mixto":
                        cola_general.append((tiempo_actual, accion, usuario))
                    elif accion == "retiro":
                        cola_retiro.append((tiempo_actual, accion, usuario))
                    else:
                        cola_pago.append((tiempo_actual, accion, usuario))

                nueva_accion = self.generar_tipo_accion()
                nuevo_usuario = self.generar_tipo_usuario(nueva_accion)

                eventos.append((
                    tiempo_actual + self.obtener_tiempo_llegada(nueva_accion, nuevo_usuario),
                    "llegada", nueva_accion, nuevo_usuario, None
                ))

            else:

                cajeros_ocupados[cajero] = 0
                cliente_cola = None

                if self.escenario == "mixto":
                    if cola_general:
                        cliente_cola = cola_general.pop(0)

                elif self.escenario == "1R_2P":
                    if cajero == 0 and cola_retiro:
                        cliente_cola = cola_retiro.pop(0)
                    elif cajero in [1, 2] and cola_pago:
                        cliente_cola = cola_pago.pop(0)

                elif self.escenario == "2R_1P":
                    if cajero in [0, 1] and cola_retiro:
                        cliente_cola = cola_retiro.pop(0)
                    elif cajero == 2 and cola_pago:
                        cliente_cola = cola_pago.pop(0)

                if cliente_cola:
                    llegada, accion, usuario = cliente_cola
                    espera = tiempo_actual - llegada
                    servicio = self.obtener_tiempo_servicio(accion, usuario)

                    cajeros_ocupados[cajero] = 1

                    eventos.append((
                        tiempo_actual + servicio,
                        "fin", accion, usuario, cajero
                    ))

                    clientes.append({
                        "tipo_accion": accion,
                        "tipo_usuario": self.nombres_usuario[usuario],
                        "tiempo_espera": espera,
                        "tiempo_servicio": servicio,
                        "tiempo_sistema": espera + servicio,
                        "cajero": cajero
                    })

        return pd.DataFrame(clientes)

    def ejecutar_replicas(self, replicas=10):

        resultados = []

        for r in range(replicas):
            df = self.simular_dia(semilla=r)
            df["replica"] = r + 1
            resultados.append(df)

        return pd.concat(resultados, ignore_index=True)


def intervalo_confianza(datos, confianza=0.95):
    media = np.mean(datos)
    error = stats.sem(datos)
    margen = error * stats.t.ppf((1 + confianza) / 2, len(datos) - 1)
    return media, media - margen, media + margen


def evaluar_escenario(nombre, num_cajeros, escenario):

    sim = BankSimulation(num_cajeros=num_cajeros, horas_operacion=8, escenario=escenario)
    resultados = sim.ejecutar_replicas(10)

    return {
        "Escenario": nombre,
        "Clientes": len(resultados),
        "Espera_Promedio": resultados["tiempo_espera"].mean(),
        "Servicio_Promedio": resultados["tiempo_servicio"].mean(),
        "Sistema_Promedio": resultados["tiempo_sistema"].mean()
    }


if __name__ == "__main__":

    sim = BankSimulation(num_cajeros=3, horas_operacion=8, escenario="mixto")
    resultados = sim.ejecutar_replicas(10)

    print("\n===== ANALISIS ESTADISTICO (10 REPLICAS) =====")

    medias_replica = resultados.groupby("replica")["tiempo_espera"].mean()
    media, li, ls = intervalo_confianza(medias_replica)

    print(f"Media espera: {media:.4f}")
    print(f"IC 95%: [{li:.4f}, {ls:.4f}]")

    print("\nPUNTO 1 - TIEMPO PROMEDIO POR CAJERO")
    tiempos_cajero = resultados.groupby("cajero")["tiempo_servicio"].mean()
    print(tiempos_cajero)
    print("Cajero más rápido:", tiempos_cajero.idxmin())
    print("Cajero más lento:", tiempos_cajero.idxmax())

    print("\nPUNTO 2 - PROMEDIO DE USUARIOS POR TIPO")
    usuarios_tipo = resultados.groupby(["tipo_accion", "tipo_usuario"]).size().reset_index(name="cantidad")
    print(usuarios_tipo)

    print("\nPUNTO 3 - USUARIOS POR RÉPLICA")
    usuarios_replica = resultados.groupby(
        ["replica", "tipo_accion", "tipo_usuario"]
    ).size().reset_index(name="cantidad")
    print(usuarios_replica)

    menores = usuarios_replica.loc[
        usuarios_replica.groupby(["tipo_accion", "tipo_usuario"])["cantidad"].idxmin()
    ]
    print("\nMenor cantidad de usuarios por tipo:")
    print(menores)

    print("\nPUNTO 4 - NECESIDAD DE NUEVO CAJERO")
    espera_promedio = resultados["tiempo_espera"].mean()
    print("Tiempo promedio de espera:", round(espera_promedio, 4))

    if espera_promedio > 5:
        print("Recomendación: agregar un nuevo cajero.")
    else:
        print("Recomendación: no se requiere un nuevo cajero.")

    print("\nPUNTO 5 - CONFIGURACIÓN ÓPTIMA")
    escenarios = [
        evaluar_escenario("Escenario 1: 3 Mixtas", 3, "mixto"),
        evaluar_escenario("Escenario 2: 1 Retiro + 2 Pago", 3, "1R_2P"),
        evaluar_escenario("Escenario 3: 2 Retiro + 1 Pago", 3, "2R_1P"),
        evaluar_escenario("Escenario 4: 4 Mixtas", 4, "mixto")
    ]

    comparacion = pd.DataFrame(escenarios)
    print(comparacion)

    mejor = comparacion.loc[comparacion["Espera_Promedio"].idxmin()]
    print("\nConfiguración óptima:", mejor["Escenario"])

    with pd.ExcelWriter("resultados_simulacion_banco.xlsx") as writer:
        resultados.to_excel(writer, sheet_name="Datos_Completos", index=False)
        usuarios_tipo.to_excel(writer, sheet_name="Usuarios_Tipo", index=False)
        usuarios_replica.to_excel(writer, sheet_name="Usuarios_Replica", index=False)
        comparacion.to_excel(writer, sheet_name="Escenarios", index=False)

    print("\nArchivo generado: resultados_simulacion_banco.xlsx")

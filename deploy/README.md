# Selbst gehosteter Azure-DevOps-Agent auf OpenShift

Damit das lange Training auf der 32-Kern-VM des OpenShift-Clusters läuft, statt auf einem
Microsoft-Agenten mit wenigen Kernen. Der Agent läuft als Pod, meldet sich in einem Agent-Pool
deiner Azure-DevOps-Organisation an und führt dort die Stufe **Train** aus.

Dieses Repository enthält nur Dateien. Es greift **nicht** auf den Cluster oder auf Azure zu und
enthält **keine Zugangsdaten**; die folgenden Schritte führst du selbst aus.

## Inhalt

| Datei | Zweck |
|---|---|
| `agent/Dockerfile`, `agent/start.sh` | Image mit uv, git, jq; registriert den Agenten beim Start und meldet ihn beim Beenden wieder ab |
| `openshift/agent.yaml` | ConfigMap, ImageStream, BuildConfig und Deployment (1 Replik) |
| `openshift/secret.template.yaml` | Vorlage für das Secret mit dem PAT (nur Vorlage, nichts eintragen und committen) |

## Schritte

1. **Pool anlegen:** Azure DevOps → Organization settings → Agent pools → *Add pool* →
   *Self-hosted*, Name z. B. `openshift-training`.
2. **PAT erstellen:** User settings → Personal access tokens, Scope nur *Agent Pools (Read & manage)*.
3. **Anmelden und Namespace wählen:**
   ```bash
   export KUBECONFIG=/home/oliver/.kcli/clusters/gfu-cluster/auth/kubeconfig   # auf der VM
   oc new-project smart-rockets
   ```
4. **Secret anlegen** (der Token landet nie in einer Datei):
   ```bash
   oc create secret generic azp-agent-token --from-literal=AZP_TOKEN='<dein PAT>'
   ```
5. **`openshift/agent.yaml` anpassen:** `AZP_URL` (`https://dev.azure.com/<Organisation>`),
   `AZP_POOL`, `TRAIN_WORKERS` und die CPU-/Speicher-Werte. Die VM hat 32 Kerne, ein Teil
   gehört OpenShift selbst – prüfe mit `oc describe node`, was frei ist.
6. **Bauen und starten:**
   ```bash
   oc apply -f deploy/openshift/agent.yaml
   oc start-build azp-agent --from-dir=deploy/agent --follow
   oc logs -f deploy/azp-agent
   ```
   Im Pool sollte der Agent nach kurzer Zeit als *Online* erscheinen.
7. **Training starten:** Pipeline manuell ausführen, `runFullTraining = true`,
   `trainingPool = openshift-training`. Die Stufe nutzt `TRAIN_WORKERS` Prozesse (Standard 24).

## Hinweise

* Der Pod braucht ausgehenden Zugriff auf `dev.azure.com`, PyPI und GitHub (uv lädt Python 3.14).
* Der PAT liegt nur im Secret und wird vor dem Start der Jobs aus der Umgebung entfernt.
* Der Pool sollte nur für dieses private Projekt genutzt werden; selbst gehostete Agenten
  führen den Code der Pipeline mit den Rechten des Pods aus.
* Aufräumen: `oc delete -f deploy/openshift/agent.yaml` und `oc delete secret azp-agent-token`;
  den Pool und den PAT in Azure DevOps ggf. löschen bzw. widerrufen.

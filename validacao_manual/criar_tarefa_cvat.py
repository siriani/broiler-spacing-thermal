"""Cria no CVAT (Tempestade) a tarefa de validação manual e importa a pré-anotação do v1 (COCO 1.0).
Roda no Tempestade: python3 criar_tarefa_cvat.py (token no Infisical casa:/cofre/cvat-tempestade campo TOKEN, lido com `sec`)."""
import os, time, json, subprocess, urllib.request, urllib.parse, uuid
B = "http://localhost:8180"; TOK = subprocess.run(["sec", "get", "TOKEN", "--path=/cofre/cvat-tempestade", "--plain"], capture_output=True, text=True, check=True).stdout.strip()
H = {"Authorization": f"Token {TOK}", "Host": "10.42.42.40"}
def req(method, path, data=None, ctype="application/json", raw=None):
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    r = urllib.request.Request(B + path, data=body, method=method, headers={**H, **({"Content-Type": ctype} if body else {})})
    with urllib.request.urlopen(r) as f:
        t = f.read(); return json.loads(t) if t else {}
def multipart(fields, files):
    bd = uuid.uuid4().hex; out = b""
    for k, v in fields.items(): out += f'--{bd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, p in files.items():
        out += f'--{bd}\r\nContent-Disposition: form-data; name="{k}"; filename="{os.path.basename(p)}"\r\nContent-Type: application/zip\r\n\r\n'.encode() + open(p, "rb").read() + b"\r\n"
    return out + f"--{bd}--\r\n".encode(), f"multipart/form-data; boundary={bd}"
def espera(rq):
    while True:
        s = req("GET", f"/api/requests/{rq}")
        if s["status"] in ("finished", "failed"): return s
        time.sleep(3)
D = os.path.expanduser("~/validacao_artigo2")
t = req("POST", "/api/tasks", {"name": "Validação manual NND – artigo2 (84 quadros, cego)", "labels": [{"name": "ave", "type": "polygon"}]})
print("tarefa", t["id"])
body, ct = multipart({"image_quality": 95, "sorting_method": "natural"}, {"client_files[0]": f"{D}/imagens.zip"})
s = espera(req("POST", f"/api/tasks/{t['id']}/data", raw=body, ctype=ct)["rq_id"]); print("dados:", s["status"], s.get("message", ""))
body, ct = multipart({}, {"annotation_file": f"{D}/preanotacao_coco.zip"})
s = espera(req("POST", f"/api/tasks/{t['id']}/annotations?format=" + urllib.parse.quote("COCO 1.0"), raw=body, ctype=ct)["rq_id"]); print("anotações:", s["status"], s.get("message", ""))
a = req("GET", f"/api/tasks/{t['id']}/annotations"); print("polígonos importados:", len(a.get("shapes", [])))
j = req("GET", f"/api/jobs?task_id={t['id']}")["results"][0]["id"]
print(f"URL: http://10.42.42.40:8180/tasks/{t['id']}/jobs/{j}")

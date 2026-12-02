"""WAiNK · обучение на images.cv Car (470 кл.) + Stanford Cars (196 кл.) + экспорт в TF.js.

Запуск (Kaggle/Colab, GPU):
    python training/train_merged.py                 # ключ из IMAGESCV_API_KEY
    python training/train_merged.py --key icv_...   # ключ аргументом
    python training/train_merged.py --zip car.zip   # ZIP с сайта images.cv
    python training/train_merged.py --dir /путь     # готовый ImageFolder
    --no-stanford                                   # только images.cv (не рекомендуется)

Всё внутри: чистка меток, слияние дублей со Stanford, аугментация в данных,
бэкап весов, конвертация в процессе (без CLI и без tensorflow_decision_forests).
"""
import argparse, json, os, random, re, sys, zipfile
import numpy as np
import tensorflow as tf

IMG, BATCH = 224, 32
EPOCHS_HEAD, EPOCHS_FT = 5, 12
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "model")
SAVED = os.path.join(ROOT, "saved_model_merged")
DATA = os.path.join(ROOT, "data_merged")

CANON_MAKES = ["AM General","Aston Martin","Land Rover","Rolls-Royce","Mercedes-Benz","Acura","Audi","BMW","Bentley","Bugatti","Buick","Cadillac","Chevrolet","Chrysler","Daewoo","Dodge","Eagle","FIAT","Ferrari","Fisker","Ford","GMC","Geo","HUMMER","Honda","Hyundai","Infiniti","Isuzu","Jaguar","Jeep","Lamborghini","Lincoln","MINI","Maybach","Mazda","McLaren","Mitsubishi","Nissan","Plymouth","Porsche","Ram","Scion","Spyker","Suzuki","Tesla","Toyota","Volkswagen","Volvo","smart"]
BODIES = ["Crew Cab","Regular Cab","Extended Cab","Quad Cab","Club Cab","SuperCab","Minivan","Convertible","Hatchback","Sedan","SUV","Coupe","Wagon","Van"]
EXCLUDE = {"taxi","sports","sedan","suv","convertible","coupe","logo","4dr","micro","beach wagon","car","extreme","trend"}
BRAND_FIX = {"mercedes benz":"Mercedes-Benz","land rover":"Land Rover","rolls royce":"Rolls-Royce","aston martin":"Aston Martin","alfa romeo":"Alfa Romeo","maruti suzuki":"Maruti Suzuki","ssang yong":"SsangYong","am general":"AM General"}
ACR = {"bmw","gmc","mg","am","nsx","wrx","sti","brz","gt","gto","fto","crv","hrv","sx4","rx","nx","ux","rc","lc","is","es","gs","ls","ct","hs","gx","lx","mrs","iq","bb","ad","xv","cx","bt","mx","h1","h2","h3","n","suv"}

MAKE_MAP = {
 "camry":"Toyota Camry","corolla":"Toyota Corolla","corona toyota":"Toyota Corona","vitz":"Toyota Vitz","yaris":"Toyota Yaris","prius":"Toyota Prius","aqua":"Toyota Aqua","crown":"Toyota Crown","verossa":"Toyota Verossa","premio":"Toyota Premio","allion":"Toyota Allion","belta":"Toyota Belta","platz":"Toyota Platz","tercel":"Toyota Tercel","carina":"Toyota Carina","caldina":"Toyota Caldina","auris":"Toyota Auris","fielder":"Toyota Corolla Fielder","axio":"Toyota Corolla Axio","ractis":"Toyota Ractis","passo":"Toyota Passo","boon":"Toyota Boon","roomy":"Toyota Roomy","raize":"Toyota Raize","rush":"Toyota Rush","harrier":"Toyota Harrier","vanguard":"Toyota Vanguard","sai":"Toyota Sai","alphard":"Toyota Alphard","vellfire":"Toyota Vellfire","voxy":"Toyota Voxy","esquire":"Toyota Esquire","freed":"Honda Freed","wish":"Toyota Wish","avanza":"Toyota Avanza","fortuner":"Toyota Fortuner","hilux":"Toyota Hilux","land cruiser prado":"Toyota Land Cruiser Prado","land cruiser sahara":"Toyota Land Cruiser","fj cruiser":"Toyota FJ Cruiser","gt86":"Toyota GT86","mr s":"Toyota MR-S","starlet":"Toyota Starlet","soluna":"Toyota Soluna","vios":"Toyota Vios","wigo":"Toyota Wigo","chr":"Toyota C-HR","mirai":"Toyota Mirai","presea":"Toyota Presea","estima":"Toyota Estima","sienta":"Toyota Sienta","hiace":"Toyota HiAce",
 "march":"Nissan March","note":"Nissan Note","tiida":"Nissan Tiida","sylphy":"Nissan Sylphy","sunny":"Nissan Sunny","bluebird":"Nissan Bluebird","primera":"Nissan Primera","pulsar":"Nissan Pulsar","teana":"Nissan Teana","cefiro":"Nissan Cefiro","gloria":"Nissan Gloria","skyline":"Nissan Skyline","dualis":"Nissan Qashqai","qashqai":"Nissan Qashqai","x trail":"Nissan X-Trail","juke":"Nissan Juke","leaf":"Nissan Leaf","e nv200":"Nissan e-NV200","navara":"Nissan Navara","patrol":"Nissan Patrol","terrano":"Nissan Terrano","serena":"Nissan Serena","wingroad":"Nissan Wingroad","ad wagon":"Nissan AD Wagon","moco":"Nissan Moco","dayz":"Nissan Dayz","urvan":"Nissan Urvan",
 "fit":"Honda Fit","fit aria":"Honda Fit Aria","fit shuttle":"Honda Fit Shuttle","insight":"Honda Insight","crz":"Honda CR-Z","crv":"Honda CR-V","hr v":"Honda HR-V","vezel":"Honda Vezel","step wagon":"Honda Stepwgn","odyssey":"Honda Odyssey","grace":"Honda Grace","city":"Honda City","civic":"Honda Civic","accord":"Honda Accord","n box":"Honda N-Box","n wgn":"Honda N-WGN","s660":"Honda S660","beat":"Honda Beat","integra":"Honda Integra",
 "a1":"Audi A1","a3":"Audi A3","a4":"Audi A4","a5":"Audi A5","a6":"Audi A6","a8":"Audi A8","q2":"Audi Q2","q3":"Audi Q3","q5":"Audi Q5","q7":"Audi Q7",
 "x1":"BMW X1","x2":"BMW X2","x3":"BMW X3","x5":"BMW X5","x5 m":"BMW X5","x5 edrive":"BMW X5","z4":"BMW Z4","i3":"BMW i3","i8":"BMW i8",
 "c160":"Mercedes-Benz C-Class","c180":"Mercedes-Benz C-Class","c200":"Mercedes-Benz C-Class","c220":"Mercedes-Benz C-Class","c250":"Mercedes-Benz C-Class","c300":"Mercedes-Benz C-Class","c350":"Mercedes-Benz C-Class","a170":"Mercedes-Benz A-Class","a180":"Mercedes-Benz A-Class","b250e":"Mercedes-Benz B-Class","e200":"Mercedes-Benz E-Class","e220":"Mercedes-Benz E-Class","e240":"Mercedes-Benz E-Class","e250":"Mercedes-Benz E-Class","e300":"Mercedes-Benz E-Class","e350":"Mercedes-Benz E-Class","s300":"Mercedes-Benz S-Class","s320":"Mercedes-Benz S-Class","s350":"Mercedes-Benz S-Class","s400":"Mercedes-Benz S-Class","s500":"Mercedes-Benz S-Class","gla 180":"Mercedes-Benz GLA","gla 200":"Mercedes-Benz GLA","cla 180":"Mercedes-Benz CLA","cla 200":"Mercedes-Benz CLA","glb":"Mercedes-Benz GLB","gle 300d":"Mercedes-Benz GLE","gle 400":"Mercedes-Benz GLE","gle 500":"Mercedes-Benz GLE","gls 500":"Mercedes-Benz GLS","ml320":"Mercedes-Benz M-Class","ml270":"Mercedes-Benz M-Class","slk 200":"Mercedes-Benz SLK","190d":"Mercedes-Benz 190",
 "s60":"Volvo S60","s80":"Volvo S80","s40":"Volvo S40","xc90":"Volvo XC90","c30":"Volvo C30",
 "axela":"Mazda Axela","demio":"Mazda Demio","cx 5":"Mazda CX-5","cx 7":"Mazda CX-7","bt 50":"Mazda BT-50","familia":"Mazda Familia","premacy":"Mazda Premacy","tribute":"Mazda Tribute","2 skyactive":"Mazda 2",
 "impreza":"Subaru Impreza","legacy":"Subaru Legacy","forester":"Subaru Forester","xv":"Subaru XV","sti":"Subaru WRX STI",
 "lancer":"Mitsubishi Lancer","galant":"Mitsubishi Galant","outlander":"Mitsubishi Outlander","pajero":"Mitsubishi Pajero","montero":"Mitsubishi Pajero","shogun":"Mitsubishi Pajero","delica":"Mitsubishi Delica","l200":"Mitsubishi L200","fto":"Mitsubishi FTO","colt":"Mitsubishi Colt","mirage":"Mitsubishi Mirage","attrage":"Mitsubishi Attrage","xpander":"Mitsubishi Xpander","rvr":"Mitsubishi RVR","i miev":"Mitsubishi i-MiEV",
 "swift":"Suzuki Swift","sx4":"Suzuki SX4","s cross":"Suzuki S-Cross","vitara":"Suzuki Vitara","grand vitara":"Suzuki Grand Vitara","escudo":"Suzuki Escudo","jimny":"Suzuki Jimny","alto":"Suzuki Alto","wagon r":"Suzuki Wagon R","wagonr":"Suzuki Wagon R","wagon r stingray":"Suzuki Wagon R","wagon r fz":"Suzuki Wagon R","wagon r fx":"Suzuki Wagon R","spacia":"Suzuki Spacia","hustler":"Suzuki Hustler","ignis":"Suzuki Ignis","baleno":"Suzuki Baleno","ciaz":"Suzuki Ciaz","esteem":"Suzuki Esteem","cultus":"Suzuki Cultus","liana":"Suzuki Liana","splash":"Suzuki Splash","celerio":"Suzuki Celerio","solio":"Suzuki Solio","every":"Suzuki Every",
 "elantra":"Hyundai Elantra","sonata":"Hyundai Sonata","accent":"Hyundai Accent","tucson":"Hyundai Tucson","santa fe":"Hyundai Santa Fe","ioniq":"Hyundai Ioniq","venue":"Hyundai Venue","grand i10":"Hyundai Grand i10","eon":"Hyundai Eon","santro":"Hyundai Santro","trajet":"Hyundai Trajet","creta":"Hyundai Creta","excel":"Hyundai Excel","stellar":"Hyundai Stellar","libero":"Hyundai Libero","pony":"Hyundai Pony",
 "rio":"Kia Rio","cerato":"Kia Cerato","optima":"Kia Optima","sportage":"Kia Sportage","sorento":"Kia Sorento","stonic":"Kia Stonic","picanto":"Kia Picanto","soul":"Kia Soul","carnival":"Kia Carnival","carens":"Kia Carens","clarus":"Kia Clarus","spectra":"Kia Spectra","kuv100":"Mahindra KUV100",
 "jetta":"Volkswagen Jetta","passat":"Volkswagen Passat","tiguan":"Volkswagen Tiguan","t cross":"Volkswagen T-Cross","vw1300":"Volkswagen Beetle","polo":"Volkswagen Polo","golf":"Volkswagen Golf",
 "focus":"Ford Focus","fiesta":"Ford Fiesta","kuga":"Ford Kuga","ecosport":"Ford EcoSport","everest":"Ford Everest","ranger":"Ford Ranger","mustang":"Ford Mustang","laser":"Ford Laser","festiva":"Ford Festiva","model t":"Ford Model T","gt":"Ford GT",
 "model s":"Tesla Model S","model x":"Tesla Model X",
 "range rover sport":"Land Rover Range Rover Sport","range rover evoque":"Land Rover Range Rover Evoque","range rover velar":"Land Rover Range Rover Velar","range rover phev":"Land Rover Range Rover","suv range rover":"Land Rover Range Rover","discovery":"Land Rover Discovery","discovery sport":"Land Rover Discovery Sport","freelander":"Land Rover Freelander","defender":"Land Rover Defender",
 "grand cherokee":"Jeep Grand Cherokee","wrangler":"Jeep Wrangler","cherokee":"Jeep Cherokee",
 "ct 200h":"Lexus CT","hs250h":"Lexus HS","nx300h":"Lexus NX","nx":"Lexus NX","rx":"Lexus RX","rx350":"Lexus RX","rx400h":"Lexus RX","lx450":"Lexus LX",
 "mini cooper":"MINI Cooper","cooper":"MINI Cooper",
 "300":"Chrysler 300",
 "305":"Peugeot 305","307":"Peugeot 307","308":"Peugeot 308","406":"Peugeot 406","407":"Peugeot 407","508":"Peugeot 508","404":"Peugeot 404","104":"Peugeot 104","cabriolet 206":"Peugeot 206","3008":"Peugeot 3008","5008":"Peugeot 5008",
 "fabia":"Skoda Fabia","karoq":"Skoda Karoq","octavia":"Skoda Octavia",
 "punto":"Fiat Punto","panda cross":"Fiat Panda","uno":"Fiat Uno","500":"Fiat 500","1100":"Fiat 1100",
 "coupe xf":"Jaguar XF","x type":"Jaguar X-Type","s type":"Jaguar S-Type","f type":"Jaguar F-Type","f pace":"Jaguar F-Pace",
 "cayenne":"Porsche Cayenne","macan":"Porsche Macan","panamera":"Porsche Panamera","718 cayman":"Porsche 718 Cayman",
 "h2":"HUMMER H2","h3":"HUMMER H3","hummer":"HUMMER H1",
 "aveo":"Chevrolet Aveo","cruze":"Chevrolet Cruze","captiva":"Chevrolet Captiva","trailblazer":"Chevrolet TrailBlazer","camaro":"Chevrolet Camaro","nubira":"Chevrolet Nubira","matiz":"Chevrolet Matiz","spark":"Chevrolet Spark",
 "corsa":"Opel Corsa","astra":"Opel Astra","insignia":"Opel Insignia","zafira":"Opel Zafira","vectra":"Opel Vectra",
 "megane":"Renault Megane","clio":"Renault Clio","logan":"Renault Logan","duster":"Renault Duster","sandero":"Renault Sandero",
 "scorpio":"Mahindra Scorpio","bolero":"Mahindra Bolero","xylo":"Mahindra Xylo","thar":"Mahindra Thar","xuv500":"Mahindra XUV500","kwid":"Renault Kwid","datsun":"Datsun","redi go":"Datsun redi-GO",
 "indica":"Tata Indica","indigo":"Tata Indigo","nano":"Tata Nano","xenon":"Tata Xenon","tiago":"Tata Tiago","nexon":"Tata Nexon","zest":"Tata Zest","bolt":"Tata Bolt","sumo":"Tata Sumo","safari":"Tata Safari","hexa":"Tata Hexa","altroz":"Tata Altroz","punch":"Tata Punch",
 "bezza":"Perodua Bezza","axia":"Perodua Axia","myvi":"Perodua MyVi","kancil":"Perodua Kancil","kelisa":"Perodua Kelisa","kenari":"Perodua Kenari","viva elite":"Perodua Viva","waja":"Proton Waja","satria":"Proton Satria","persona":"Proton Persona","genx nano":"Proton Gen-2",
 "emgrand":"Geely Emgrand","voleex":"Great Wall Voleex","hover":"Great Wall Hover","deer":"Great Wall Deer","safe":"Great Wall Safe",
 "tivoli":"SsangYong Tivoli","korando":"SsangYong Korando","kyron":"SsangYong Kyron","rexton":"SsangYong Rexton","actyon":"SsangYong Actyon","musso":"SsangYong Musso","rodium":"SsangYong Rodius","stavic":"SsangYong Stavic",
 "qq":"Chery QQ","tiggo":"Chery Tiggo","amulet":"Chery Amulet","bonus":"Chery Bonus","very":"Chery Very","kimo":"Chery Kimo","fora":"Chery Fora","eastar":"Chery Eastar","m11":"Chery M11","zotye":"Zotye","zs":"MG ZS","hs":"MG HS","mg":"MG",
}

def clean(raw):
    raw = raw.strip()
    if re.search(r"\s(19|20)\d{2}$", raw) and any(raw.startswith(m + " ") for m in CANON_MAKES):
        return raw
    n = re.sub(r"\s+car$", "", raw.lower()).strip()
    n = re.sub(r"[_\-]+", " ", n)
    n = re.sub(r"\s+(19|20)\d{2}$", "", n).strip()
    if not n or n in EXCLUDE: return None
    n = MAKE_MAP.get(n, n)
    if re.fullmatch(r"[1-7]\d{2}[a-z]{0,2}", n): n = "BMW " + n[0] + " Series"
    for k, v in BRAND_FIX.items():
        if n.lower().startswith(k): n = v + n[len(k):]; break
    return " ".join((w.lower().upper() if w.lower() in ACR else w[:1].upper() + w[1:]) for w in n.split())

def parse_canon(lab):
    s = lab.strip()
    y = re.search(r"\s(19|20)\d{2}$", s)
    year = int(y.group(0)) if y else None
    if y: s = s[:y.start()].strip()
    body = None
    for b in BODIES:
        if s.endswith(" " + b): body = b; s = s[:-(len(b) + 1)].strip(); break
    if not body:
        for b in BODIES:
            i = s.find(" " + b + " ")
            if i >= 0: body = b; s = (s[:i] + s[i + len(b) + 1:]).strip(); break
    mk = next((m for m in CANON_MAKES if s.startswith(m + " ")), s.split()[0] if s else "")
    return mk, s[len(mk):].strip(), body, year

def find_root(base):
    for dp, _, _ in os.walk(base):
        if os.path.isdir(os.path.join(dp, "data", "train")): return os.path.join(dp, "data")
        if os.path.isdir(os.path.join(dp, "train")): return dp
    return base

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
def collect(root):
    items = []
    splits = [s for s in ("train", "val", "test") if os.path.isdir(os.path.join(root, s))]
    if splits:
        for s in splits:
            for cls in sorted(os.listdir(os.path.join(root, s))):
                cd = os.path.join(root, s, cls)
                if not os.path.isdir(cd): continue
                lab = clean(cls)
                if not lab: continue
                for f in os.listdir(cd):
                    if f.lower().endswith(EXTS): items.append((os.path.join(cd, f), lab, s))
    else:
        for cls in sorted(os.listdir(root)):
            cd = os.path.join(root, cls)
            if not os.path.isdir(cd): continue
            lab = clean(cls)
            if not lab: continue
            for f in os.listdir(cd):
                if f.lower().endswith(EXTS): items.append((os.path.join(cd, f), lab, None))
    return items

def stratify(items):
    by = {}
    for it in items: by.setdefault(it[1], []).append(it)
    rng = random.Random(42); out = []
    for lab, lst in by.items():
        rng.shuffle(lst); n = len(lst); a = max(1, int(n * .8)); b = max(a + 1, int(n * .9))
        out += [(p, l, "train") for p, l, _ in lst[:a]]
        out += [(p, l, "val") for p, l, _ in lst[a:b]]
        out += [(p, l, "test") for p, l, _ in lst[b:]]
    return out

def merge_stanford(root):
    from datasets import load_dataset
    written = set()
    for split in ("train", "test"):
        ds = load_dataset("tanganke/stanford_cars", split=split)
        names = ds.features["label"].names
        for i, ex in enumerate(ds):
            lab = names[ex["label"]]
            d = os.path.join(root, split, lab); os.makedirs(d, exist_ok=True)
            ex["image"].convert("RGB").save(os.path.join(d, "sf_%d.jpg" % i), quality=92)
            written.add(lab)
    print("Stanford добавлен:", len(written), "классов")
    return written

def unify(items, sf_labels):
    idx = {}
    for lab in sf_labels:
        mk, md, _, _ = parse_canon(lab)
        idx.setdefault((mk.lower(), md.lower()), []).append(lab)
    remap = {}
    for lab in sorted({l for _, l, _ in items}):
        if lab in sf_labels: continue
        mk, md, _, _ = parse_canon(lab)
        if not mk or not md: continue
        a = set(md.lower().split()); cands = []
        for (m, d), v in idx.items():
            if m != mk.lower(): continue
            b = set(d.split())
            if a & b and (a <= b or b <= a): cands += v
        if cands: remap[lab] = sorted(cands)[0]
    print("Слито дублей со Stanford:", len(remap))
    return [(p, remap.get(l, l), s) for p, l, s in items]

ap = argparse.ArgumentParser()
ap.add_argument("--key"); ap.add_argument("--zip"); ap.add_argument("--dir"); ap.add_argument("--no-stanford", action="store_true")
args = ap.parse_args()

os.makedirs(DATA, exist_ok=True)
if args.zip:
    with zipfile.ZipFile(args.zip) as z: z.extractall(DATA)
    root = find_root(DATA)
elif args.dir:
    root = find_root(args.dir)
else:
    key = args.key or os.environ.get("IMAGESCV_API_KEY")
    if not key: sys.exit("Нужен ключ images.cv: --key, IMAGESCV_API_KEY, либо --zip/--dir")
    import imagescv
    imagescv.login(key)
    imagescv.load("car", size="size_256", color="color", split=(0.8, 0.1, 0.1), download_path=DATA)
    root = find_root(DATA)
print("Данные:", root)

sf = set() if args.no_stanford else merge_stanford(root)
items = collect(root)
if sf: items = unify(items, sf)
flat = [it for it in items if it[2] is None]
if flat: items = [it for it in items if it[2] is not None] + stratify(flat)
labels = sorted({l for _, l, _ in items})
li = {l: i for i, l in enumerate(labels)}
print("ИТОГО классов:", len(labels), "| изображений:", len(items))
if len(labels) < 2: sys.exit("Слишком мало классов")

aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomZoom(0.12), tf.keras.layers.RandomTranslation(0.06, 0.06),
    tf.keras.layers.RandomContrast(0.15), tf.keras.layers.RandomBrightness(0.10),
], name="aug")

def make_ds(split, training):
    sub = [(p, li[l]) for p, l, s in items if s == split or (split == "val" and s == "test")]
    if not sub: raise SystemExit("Пустой сплит: " + split)
    d = tf.data.Dataset.from_tensor_slices(([p for p, _ in sub], [y for _, y in sub]))
    if training: d = d.shuffle(min(len(sub), 8192))
    def load(path, y):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG)); img = tf.cast(img, tf.float32); img.set_shape((IMG, IMG, 3))
        if training: img = aug(img, training=True)
        return img, y
    d = d.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    d = d.apply(tf.data.experimental.ignore_errors())
    return d.batch(BATCH).prefetch(tf.data.AUTOTUNE)

train, val = make_ds("train", True), make_ds("val", False)
backbone = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3), pooling="avg")
backbone.trainable = False
inp = tf.keras.Input((IMG, IMG, 3)); x = backbone(inp, training=False)
x = tf.keras.layers.Dropout(0.3)(x); out = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
model = tf.keras.Model(inp, out)
cb = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.3, patience=2),
      tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS_HEAD, callbacks=cb)
backbone.trainable = True
for layer in backbone.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS_FT, callbacks=cb)
print("Val accuracy:", model.evaluate(val))

try: model.export(SAVED)
except AttributeError: tf.saved_model.save(model, SAVED)
with zipfile.ZipFile(os.path.join(ROOT, "saved_model_merged_backup.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(SAVED):
        for f in fs:
            p = os.path.join(r, f); z.write(p, os.path.relpath(p, ROOT))
print("Бэкап весов:", os.path.join(ROOT, "saved_model_merged_backup.zip"))

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as f: json.dump(labels, f, ensure_ascii=False)

from unittest.mock import MagicMock
sys.modules.setdefault("tensorflow_decision_forests", MagicMock())
from tensorflowjs.converters import tf_saved_model_conversion_v2
tf_saved_model_conversion_v2.convert_tf_saved_model(
    SAVED, OUT, signature_def="serving_default", saved_model_tags="serve",
    control_flow_v2=True, quantization_dtype_map={"uint8": "*"})
print("ГОТОВО:", os.listdir(OUT))
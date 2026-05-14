import threading
import webbrowser
from pathlib import Path
from tkinter import END, StringVar, Tk, Toplevel, filedialog, messagebox
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

from classifier_bridge import predict_food_class
from food_labels import category_title
from multimodal_search import search_by_image, search_by_text


BG = "#f4f0e9"
SIDEBAR = "#17131f"
SIDEBAR_SOFT = "#241b33"
SURFACE = "#fffdf9"
SURFACE_ALT = "#f7f1e8"
INK = "#221c18"
MUTED = "#776d63"
LINE = "#e5d9c8"
ACCENT = "#8b3dff"
ACCENT_DARK = "#6424c9"
ACCENT_SOFT = "#efe5ff"
GOLD = "#d6942c"
GOOD = "#2f8f61"
BAD = "#b94a48"
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
PREVIEW_W = 360
PREVIEW_H = 270
APP_DIR = Path(__file__).resolve().parent
CHEF_CAT_PATH = APP_DIR / "assets" / "chef_cat.jpg"

RU_DISH_NAMES = {
    "gamburger": "гамбургер",
    "salads": "салат",
    "shashlyk": "шашлык",
    "frikadeljki": "фрикадельки",
    "hot_dog": "хот-дог",
    "lazanja": "лазанья",
    "byuda_iz_ryby": "рыбное блюдо",
    "syrniki": "сырники",
    "draniki": "драники",
    "plov": "плов",
    "rolli": "роллы",
    "peljmeni": "пельмени",
    "vareniki": "вареники",
    "shaurma": "шаурма",
    "steik": "стейк",
    "ratatuj": "рататуй",
    "musaka": "мусака",
    "befstroganov": "бефстроганов",
    "panini": "панини",
    "takos": "такос",
    "kesadilja": "кесадилья",
}


class FoodSearchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Мультимодальный поиск рецептов")
        self.root.geometry("1260x800")
        self.root.minsize(1060, 690)
        self.root.configure(bg=BG)

        self.query_var = StringVar(value="гамбургеры")
        self.top_k_var = StringVar(value="7")
        self.status_var = StringVar(value="Готово")
        self.selected_file_var = StringVar(value="Фото не выбрано")
        self.mode_var = StringVar(value="Поиск по тексту")

        self.image_path = None
        self.results = []
        self.preview_image = None
        self.empty_preview = None
        self.chef_cat_image = None
        self.classification_popup_image = None

        self.configure_style()
        self.build_layout()
        self.clear_preview()

    def configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", font=("Segoe UI", 10), background=BG, foreground=INK)
        style.configure("App.TFrame", background=BG)
        style.configure("Sidebar.TFrame", background=SIDEBAR)
        style.configure("Card.TFrame", background=SURFACE, relief="flat")
        style.configure("AltCard.TFrame", background=SURFACE_ALT, relief="flat")

        style.configure("Hero.TLabel", background=SIDEBAR, foreground="#ffffff", font=("Segoe UI Semibold", 25))
        style.configure("HeroSub.TLabel", background=SIDEBAR, foreground="#c9bed8", font=("Segoe UI", 10))
        style.configure("SideTitle.TLabel", background=SIDEBAR, foreground="#ffffff", font=("Segoe UI Semibold", 12))
        style.configure("SideText.TLabel", background=SIDEBAR, foreground="#b8adc8", font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG, foreground=INK, font=("Segoe UI Semibold", 19))
        style.configure("CardTitle.TLabel", background=SURFACE, foreground=INK, font=("Segoe UI Semibold", 15))
        style.configure("CardBig.TLabel", background=SURFACE, foreground=INK, font=("Segoe UI Semibold", 20))
        style.configure("Muted.TLabel", background=SURFACE, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("MutedBg.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Link.TLabel", background=SURFACE, foreground=ACCENT_DARK, font=("Segoe UI", 10))
        style.configure("StatusGood.TLabel", background=BG, foreground=GOOD, font=("Segoe UI Semibold", 10))
        style.configure("Chip.TLabel", background=ACCENT_SOFT, foreground=ACCENT_DARK, font=("Segoe UI Semibold", 9))

        style.configure(
            "Primary.TButton",
            background=ACCENT,
            foreground="#ffffff",
            bordercolor=ACCENT,
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            focusthickness=0,
            padding=(16, 10),
            font=("Segoe UI Semibold", 10),
        )
        style.map("Primary.TButton", background=[("active", ACCENT_DARK), ("disabled", "#cdb9f2")])

        style.configure(
            "Ghost.TButton",
            background="#fff8ee",
            foreground=INK,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            focusthickness=0,
            padding=(13, 9),
            font=("Segoe UI Semibold", 10),
        )
        style.map("Ghost.TButton", background=[("active", "#f4eadc"), ("disabled", "#f4f0ea")])

        style.configure(
            "Preset.TButton",
            background=SIDEBAR_SOFT,
            foreground="#efe8ff",
            bordercolor=SIDEBAR_SOFT,
            lightcolor=SIDEBAR_SOFT,
            darkcolor=SIDEBAR_SOFT,
            focusthickness=0,
            padding=(12, 8),
            font=("Segoe UI Semibold", 9),
        )
        style.map("Preset.TButton", background=[("active", "#342348")])

        style.configure(
            "TEntry",
            fieldbackground="#ffffff",
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            padding=10,
            font=("Segoe UI", 11),
        )
        style.configure(
            "TSpinbox",
            fieldbackground="#ffffff",
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            arrowsize=14,
            padding=9,
            font=("Segoe UI", 11),
        )

        style.configure(
            "Food.Treeview",
            background=SURFACE,
            fieldbackground=SURFACE,
            foreground=INK,
            bordercolor=SURFACE,
            rowheight=42,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Food.Treeview.Heading",
            background="#eee4d6",
            foreground=INK,
            relief="flat",
            font=("Segoe UI Semibold", 10),
        )
        style.map("Food.Treeview", background=[("selected", "#eadfff")], foreground=[("selected", INK)])

        style.configure("Search.Horizontal.TProgressbar", troughcolor="#eee4d6", background=ACCENT)

    def build_layout(self):
        shell = ttk.Frame(self.root, style="App.TFrame")
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(shell, style="Sidebar.TFrame", padding=(24, 26))
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.configure(width=285)
        sidebar.grid_propagate(False)

        ttk.Label(sidebar, text="FoodLens", style="Hero.TLabel").pack(anchor="w")
        ttk.Label(
            sidebar,
            text="Мультимодальный поиск\nрецептов на CLIP ViT-B/32",
            style="HeroSub.TLabel",
            justify="left",
        ).pack(anchor="w", pady=(8, 26))

        ttk.Label(sidebar, text="Быстрые запросы", style="SideTitle.TLabel").pack(anchor="w", pady=(0, 10))
        for preset in ("гамбургеры", "салаты", "шашлык", "хот-дог", "лазанья", "рыба"):
            ttk.Button(
                sidebar,
                text=preset,
                style="Preset.TButton",
                command=lambda value=preset: self.apply_preset(value),
            ).pack(fill="x", pady=4)

        self.chef_cat_label = ttk.Label(sidebar, background=SIDEBAR)
        self.chef_cat_label.pack(anchor="center", pady=(18, 6))
        self.load_chef_cat()
        ttk.Label(sidebar, text="шеф-кот одобряет поиск", style="SideText.TLabel").pack(anchor="center")

        ttk.Label(sidebar, text="Режимы", style="SideTitle.TLabel").pack(anchor="w", pady=(18, 8))
        ttk.Label(
            sidebar,
            text="Текст -> картинки\nФото -> похожие фото\nКлассификатор -> поиск",
            style="SideText.TLabel",
            justify="left",
        ).pack(anchor="w")

        main = ttk.Frame(shell, style="App.TFrame", padding=(24, 22))
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)

        header = ttk.Frame(main, style="App.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        header.columnconfigure(0, weight=1)

        ttk.Label(header, text="Поиск рецептов по тексту или фото", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="Результаты показывают похожие изображения, score, категорию и ссылку на Rambler Еда.",
            style="MutedBg.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        self.status_label = ttk.Label(header, textvariable=self.status_var, style="StatusGood.TLabel")
        self.status_label.grid(row=0, column=1, rowspan=2, sticky="e")

        search_card = ttk.Frame(main, style="Card.TFrame", padding=18)
        search_card.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        search_card.columnconfigure(0, weight=1)

        ttk.Label(search_card, text="Запрос", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(search_card, text="Top-K", style="Muted.TLabel").grid(row=0, column=1, sticky="w", padx=(12, 0))

        self.query_entry = ttk.Entry(search_card, textvariable=self.query_var)
        self.query_entry.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.query_entry.bind("<Return>", lambda _event: self.run_text_search())

        self.top_k_spinbox = ttk.Spinbox(search_card, from_=1, to=50, width=7, textvariable=self.top_k_var)
        self.top_k_spinbox.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=(6, 0))

        self.text_button = ttk.Button(search_card, text="Найти по тексту", style="Primary.TButton", command=self.run_text_search)
        self.text_button.grid(row=1, column=2, padx=(14, 0), pady=(6, 0))

        self.choose_button = ttk.Button(search_card, text="Выбрать фото", style="Ghost.TButton", command=self.choose_image)
        self.choose_button.grid(row=1, column=3, padx=(8, 0), pady=(6, 0))

        self.image_button = ttk.Button(search_card, text="Похожие по фото", style="Ghost.TButton", command=self.run_image_search)
        self.image_button.grid(row=1, column=4, padx=(8, 0), pady=(6, 0))

        self.classify_button = ttk.Button(search_card, text="Определить блюдо", style="Ghost.TButton", command=self.run_classified_search)
        self.classify_button.grid(row=1, column=5, padx=(8, 0), pady=(6, 0))

        self.progress = ttk.Progressbar(search_card, mode="indeterminate", style="Search.Horizontal.TProgressbar")
        self.progress.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(14, 0))
        self.progress.grid_remove()

        ttk.Label(search_card, textvariable=self.selected_file_var, style="Muted.TLabel").grid(
            row=3, column=0, columnspan=6, sticky="w", pady=(9, 0)
        )

        content = ttk.Frame(main, style="App.TFrame")
        content.grid(row=2, column=0, sticky="nsew")
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=1, minsize=430)
        content.rowconfigure(0, weight=1)

        results_card = ttk.Frame(content, style="Card.TFrame", padding=16)
        results_card.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        results_card.columnconfigure(0, weight=1)
        results_card.rowconfigure(1, weight=1)

        results_head = ttk.Frame(results_card, style="Card.TFrame")
        results_head.grid(row=0, column=0, sticky="ew")
        results_head.columnconfigure(0, weight=1)
        ttk.Label(results_head, text="Результаты поиска", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        self.result_count_label = ttk.Label(results_head, text="0 результатов", style="Muted.TLabel")
        self.result_count_label.grid(row=0, column=1, sticky="e")

        table_frame = ttk.Frame(results_card, style="Card.TFrame")
        table_frame.grid(row=1, column=0, sticky="nsew", pady=(14, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        columns = ("rank", "score", "title", "url")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", style="Food.Treeview", selectmode="browse")
        self.tree.heading("rank", text="#")
        self.tree.heading("score", text="Score")
        self.tree.heading("title", text="Блюдо")
        self.tree.heading("url", text="Ссылка Rambler")
        self.tree.column("rank", width=54, anchor="center", stretch=False)
        self.tree.column("score", width=86, anchor="center", stretch=False)
        self.tree.column("title", width=200, anchor="w", stretch=False)
        self.tree.column("url", width=460, anchor="w")
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self.show_selected)
        self.tree.bind("<Double-1>", self.open_selected_url)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)

        preview_card = ttk.Frame(content, style="Card.TFrame", padding=18)
        preview_card.grid(row=0, column=1, sticky="nsew")
        preview_card.columnconfigure(0, weight=1)
        preview_card.grid_propagate(False)

        ttk.Label(preview_card, text="Превью рецепта", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")

        self.image_box = ttk.Label(preview_card, background=SURFACE_ALT, anchor="center")
        self.image_box.grid(row=1, column=0, sticky="ew", pady=(14, 18))
        self.image_box.configure(width=PREVIEW_W)

        self.mode_chip = ttk.Label(preview_card, text="Поиск по тексту", style="Chip.TLabel", padding=(10, 5))
        self.mode_chip.grid(row=2, column=0, sticky="w")

        self.title_label = ttk.Label(preview_card, text="Выберите результат", style="CardBig.TLabel", wraplength=420, justify="left")
        self.title_label.grid(row=3, column=0, sticky="ew", pady=(14, 0))

        self.score_label = ttk.Label(preview_card, text="", style="Muted.TLabel")
        self.score_label.grid(row=4, column=0, sticky="w", pady=(8, 0))

        self.url_label = ttk.Label(preview_card, text="", style="Link.TLabel", wraplength=420, cursor="hand2")
        self.url_label.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        self.url_label.bind("<Button-1>", self.open_selected_url)

        self.open_button = ttk.Button(preview_card, text="Открыть рецепт", style="Primary.TButton", command=self.open_selected_url)
        self.open_button.grid(row=6, column=0, sticky="ew", pady=(20, 0))

    def apply_preset(self, value):
        self.query_var.set(value)
        self.run_text_search()

    def load_chef_cat(self):
        if not CHEF_CAT_PATH.exists():
            return

        image = Image.open(CHEF_CAT_PATH).convert("RGB")
        image = ImageOps.contain(image, (188, 118), method=LANCZOS)

        canvas = Image.new("RGBA", (198, 128), SIDEBAR)
        card = Image.new("RGBA", (188, 118), "#ffffff")
        x = (card.width - image.width) // 2
        y = (card.height - image.height) // 2
        card.paste(image, (x, y))

        mask = Image.new("L", card.size, 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((0, 0, card.width, card.height), radius=18, fill=255)
        canvas.paste(card, (5, 5), mask)

        self.chef_cat_image = ImageTk.PhotoImage(canvas.convert("RGB"))
        self.chef_cat_label.configure(image=self.chef_cat_image)

    def top_k(self):
        try:
            return max(1, int(self.top_k_var.get()))
        except ValueError:
            return 5

    def set_busy(self, busy):
        state = "disabled" if busy else "normal"
        for widget in (
            self.query_entry,
            self.top_k_spinbox,
            self.text_button,
            self.choose_button,
            self.image_button,
            self.classify_button,
            self.open_button,
        ):
            widget.configure(state=state)

        if busy:
            self.progress.grid()
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def run_worker(self, status, worker, on_success=None):
        self.status_var.set(status)
        self.set_busy(True)
        on_success = on_success or self.finish_results

        def target():
            try:
                result = worker()
                self.root.after(0, lambda: on_success(result))
            except Exception as error:
                self.root.after(0, lambda: self.finish_error(error))

        threading.Thread(target=target, daemon=True).start()

    def finish_results(self, results):
        self.set_busy(False)
        self.render_results(results)

    def finish_classification(self, predictions):
        self.set_busy(False)
        self.render_classification(predictions)

    def finish_error(self, error):
        self.set_busy(False)
        self.status_var.set("Ошибка")
        messagebox.showerror("Ошибка поиска", str(error))

    def run_text_search(self):
        query = self.query_var.get().strip()
        if not query:
            messagebox.showwarning("Пустой запрос", "Введите блюдо, например: гамбургеры")
            return
        self.mode_var.set("Поиск по тексту")
        self.run_worker("Ищу по тексту...", lambda: search_by_text(query, self.top_k(), save=False))

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Выберите фото блюда",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.webp"), ("Все файлы", "*.*")],
        )
        if path:
            self.image_path = Path(path)
            display = str(self.image_path)
            if len(display) > 105:
                display = "..." + display[-102:]
            self.selected_file_var.set(f"Выбрано фото: {display}")

    def run_image_search(self):
        if not self.image_path:
            self.choose_image()
        if self.image_path:
            self.mode_var.set("Поиск по фото")
            self.run_worker("Ищу похожие рецепты...", lambda: search_by_image(self.image_path, self.top_k(), save=False))

    def run_classified_search(self):
        if not self.image_path:
            self.choose_image()
        if not self.image_path:
            return

        def worker():
            return predict_food_class(self.image_path, top_k=3)

        self.mode_var.set("Определение блюда")
        self.run_worker("Определяю блюдо...", worker, on_success=self.finish_classification)

    def render_results(self, results):
        self.results = results
        for item in self.tree.get_children():
            self.tree.delete(item)

        for place, row in enumerate(results, start=1):
            score = row["score"]
            self.tree.insert(
                "",
                END,
                iid=str(place - 1),
                values=(f"{place:02d}", f"{score:.3f}", row["title"], row.get("url", "")),
                tags=("strong",) if score >= 0.5 else (),
            )

        self.result_count_label.configure(text=f"{len(results)} результатов")
        if results:
            self.tree.selection_set("0")
            self.tree.focus("0")
            self.show_selected()
            self.status_var.set(f"Найдено: {len(results)}")
        else:
            self.status_var.set("Ничего не найдено")
            self.clear_preview()

    def dish_name(self, category):
        return RU_DISH_NAMES.get(category, category_title(category))

    def render_classification(self, predictions):
        if not predictions:
            self.status_var.set("Не удалось определить блюдо")
            return

        best_category, best_confidence = predictions[0]
        best_name = self.dish_name(best_category)
        details = []
        for category, confidence in predictions[:3]:
            details.append(f"{self.dish_name(category)}: {confidence:.1%}")

        self.mode_chip.configure(text="Определение блюда")
        self.title_label.configure(text=f"Это похоже на: {best_name}")
        self.score_label.configure(text="Топ вариантов: " + "  |  ".join(details))
        self.url_label.configure(text="Теперь можно нажать \"Похожие по фото\" или найти блюдо по тексту.")
        self.status_var.set(f"Определено: {best_name} ({best_confidence:.1%})")
        self.open_button.configure(state="disabled")

        if self.image_path:
            self.set_preview_image(self.image_path)
            self.show_classification_popup(best_name, best_confidence, predictions)

    def show_classification_popup(self, best_name, best_confidence, predictions):
        popup = Toplevel(self.root)
        popup.title("Результат определения блюда")
        popup.configure(bg=BG)
        popup.transient(self.root)
        popup.grab_set()
        popup.resizable(False, False)

        card = ttk.Frame(popup, style="Card.TFrame", padding=22)
        card.pack(fill="both", expand=True, padx=18, pady=18)

        ttk.Label(card, text="Я думаю, это...", style="Muted.TLabel").pack(anchor="center")
        ttk.Label(
            card,
            text=best_name,
            style="CardBig.TLabel",
            font=("Segoe UI Semibold", 24),
            justify="center",
        ).pack(anchor="center", pady=(4, 10))

        if self.image_path:
            image = Image.open(self.image_path).convert("RGB")
            image = ImageOps.contain(image, (430, 300), method=LANCZOS)
            canvas = Image.new("RGBA", (450, 320), SURFACE_ALT)
            photo_card = Image.new("RGBA", (430, 300), "#ffffff")
            x = (photo_card.width - image.width) // 2
            y = (photo_card.height - image.height) // 2
            photo_card.paste(image, (x, y))

            mask = Image.new("L", photo_card.size, 0)
            mask_draw = ImageDraw.Draw(mask)
            mask_draw.rounded_rectangle((0, 0, photo_card.width, photo_card.height), radius=18, fill=255)
            canvas.paste(photo_card, (10, 10), mask)

            self.classification_popup_image = ImageTk.PhotoImage(canvas.convert("RGB"))
            ttk.Label(card, image=self.classification_popup_image, background=SURFACE).pack(pady=(4, 12))

        percent = best_confidence * 100
        ttk.Label(
            card,
            text=f"Уверенность модели: {percent:.1f}%",
            style="CardTitle.TLabel",
        ).pack(anchor="center")

        confidence = ttk.Progressbar(card, mode="determinate", maximum=100, value=percent, style="Search.Horizontal.TProgressbar")
        confidence.pack(fill="x", pady=(8, 14))

        variants = "   |   ".join(
            f"{self.dish_name(category)} {confidence_value:.1%}"
            for category, confidence_value in predictions[:3]
        )
        ttk.Label(card, text=f"Топ вариантов: {variants}", style="Muted.TLabel", wraplength=460, justify="center").pack(
            anchor="center", pady=(0, 16)
        )

        actions = ttk.Frame(card, style="Card.TFrame")
        actions.pack(fill="x")
        ttk.Button(actions, text="Окей", style="Primary.TButton", command=popup.destroy).pack(side="right")

        popup.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - popup.winfo_width()) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - popup.winfo_height()) // 2
        popup.geometry(f"+{max(x, 0)}+{max(y, 0)}")

    def selected_index(self):
        selection = self.tree.selection()
        if not selection:
            return None
        return int(selection[0])

    def show_selected(self, _event=None):
        index = self.selected_index()
        if index is None or index >= len(self.results):
            return

        row = self.results[index]
        score = row["score"]
        self.mode_chip.configure(text=self.mode_var.get())
        self.title_label.configure(text=row["title"])
        self.score_label.configure(text=f"Оценка похожести: {score:.4f}")
        self.url_label.configure(text=row.get("url", ""))
        self.open_button.configure(state="normal")
        self.set_preview_image(Path(row["image_path"]))

    def set_preview_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        image = ImageOps.contain(image, (PREVIEW_W - 28, PREVIEW_H - 28), method=LANCZOS)

        canvas = Image.new("RGBA", (PREVIEW_W, PREVIEW_H), SURFACE_ALT)
        shadow = Image.new("RGBA", (PREVIEW_W, PREVIEW_H), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow)
        shadow_draw.rounded_rectangle(
            (18, 18, PREVIEW_W - 12, PREVIEW_H - 10),
            radius=18,
            fill=(0, 0, 0, 28),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(8))
        canvas.alpha_composite(shadow)

        photo_card = Image.new("RGBA", (PREVIEW_W - 28, PREVIEW_H - 28), "#ffffff")
        x = (photo_card.width - image.width) // 2
        y = (photo_card.height - image.height) // 2
        photo_card.paste(image, (x, y))

        mask = Image.new("L", photo_card.size, 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.rounded_rectangle((0, 0, photo_card.width, photo_card.height), radius=16, fill=255)
        canvas.paste(photo_card, (14, 14), mask)

        self.preview_image = ImageTk.PhotoImage(canvas.convert("RGB"))
        self.image_box.configure(image=self.preview_image)

    def make_empty_preview(self):
        canvas = Image.new("RGB", (PREVIEW_W, PREVIEW_H), SURFACE_ALT)
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle((24, 28, PREVIEW_W - 24, PREVIEW_H - 28), radius=24, fill="#ffffff", outline="#decfbb", width=2)
        draw.ellipse((PREVIEW_W // 2 - 34, 82, PREVIEW_W // 2 + 34, 150), fill="#eadfff", outline=ACCENT)
        draw.rectangle((PREVIEW_W // 2 - 78, 178, PREVIEW_W // 2 + 78, 194), fill="#decfbb")
        draw.text((PREVIEW_W // 2 - 70, 210), "vyberite rezultat", fill=MUTED)
        return ImageTk.PhotoImage(canvas)

    def clear_preview(self):
        self.empty_preview = self.make_empty_preview()
        self.image_box.configure(image=self.empty_preview)
        self.mode_chip.configure(text="Ожидание")
        self.title_label.configure(text="Выберите результат")
        self.score_label.configure(text="")
        self.url_label.configure(text="")
        self.open_button.configure(state="disabled")

    def open_selected_url(self, _event=None):
        index = self.selected_index()
        if index is None or index >= len(self.results):
            return
        url = self.results[index].get("url")
        if url:
            webbrowser.open(url)


def main():
    root = Tk()
    FoodSearchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

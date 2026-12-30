"""Plain-language tooltips for the Index, Repair, Qdrant, Models, and Statistics controls.

The window and the tests share this table, so the wording can be checked
without opening a window. The first sentence says what that control does.
Later sentences are the warning or the extra detail. Each sentence is short.
"""

from __future__ import annotations

TIPS: dict[str, str] = {
    "show_explanations": (
        "Shows each explanation on the page you are looking at, without hovering. "
        "Turn this off and that text hides. "
        "Hover tips stay on."
    ),
    "qdrant": (
        "Shows whether Qdrant is running and the collection is answering. "
        "While a write is still moving, this says so and says not to restart Qdrant or delete the index. "
        "Ready for changes means the collection answered. "
        "Green means ready. "
        "Blue is a pause that is still working. "
        "Amber means leave Qdrant running. "
        "Red needs attention."
    ),
    "activity": (
        "Shows what Turbo is doing when the file list is still. "
        "Green is indexing or idle. "
        "Blue is a pause that is still working, such as saving records after Stop. "
        "Amber means leave Qdrant running. "
        "Red needs attention."
    ),
    "qdrant_gate": (
        "Blocks changes until the collection answers. "
        "Qdrant is not ready for changes yet. "
        "This stays off until the collection answers."
    ),
    "col_file": (
        "Shows the file name and what kind of row it is. "
        "Blue names are ZIM files. "
        "Amber names are uploads. "
        "kb_uploads and zim are folders. "
        "Click the arrow to open or close one. "
        "A closed folder does not list its files until it is opened. "
        "The file being indexed stays in the row above the list. "
        "When a second file is being read at the same time, it stays in that row too. "
        "Finished reads wait in memory. "
        "After that text passes about a quarter of system memory, they wait on disk. "
        "Hover a row for its full path. "
        "A red asterisk to the left of the name means that file is prioritized. "
        "A green triangle on a folder-tree row means that file is the one indexing."
    ),
    "col_type": (
        "Shows the file type. "
        "A file can be zim, pdf, docx, epub, txt, md, rtf, or a picture such as jpg or png. "
        "A folder row says folder."
    ),
    "col_status": (
        "Shows where this file is in the work. "
        "The words are Waiting, Waiting OCR, finding, documents, HTML, text, OCR, indexing, indexed, partial, failed, or needs NOMAD. "
        "Waiting OCR means the ZIM's pages are stored and PDFs from it are still in the OCR queue. "
        "Under Internal Zim Documents, finding means that ZIM's list is still growing. "
        "Documents means its pages are stored and the bar counts documents stored."
    ),
    "col_progress": (
        "Shows saved work and work still being read. "
        "While a file is being embedded, the faded bar is chunks that already have vectors. "
        "The solid bar is what is saved in the knowledge base. "
        "A chunk is one piece of text from a page. "
        "A vector is a list of numbers. "
        "The label is the saved percent, then the processed percent. "
        "A ZIM fills the solid bar once for HTML, again for other text, and again for OCR. "
        "Green is HTML. "
        "Blue is other text, including text stored after a page is recognized. "
        "Orange is recognizing a page. "
        "While OCR is reading, this is one bar for the pages read. "
        "The bar under Internal Zim Documents is how many of that ZIM's documents are stored."
    ),
    "settings_index": (
        "Chooses where indexing runs. "
        "The choices are CPU, or an NVIDIA card. "
        "The card is used the next time you start. "
        "AMD and Intel cards are not used for indexing."
    ),
    "settings_ocr": (
        "Chooses where OCR runs. "
        "The choices are CPU, or a card. "
        "The program picks the reader for that card. "
        "GPU stays off until the GPU reader is installed from this page. "
        "The choice is saved and applies to the next file. "
        "A different device can read pages while indexing is running."
    ),
    "settings_install": (
        "Downloads PyTorch and EasyOCR into this user's home folder. "
        "It is a few gigabytes and needs a network connection. "
        "GPU OCR turns on when the download finishes and a small check on the card succeeds. "
        "The English models download the first time a page is read."
    ),
    "settings_engine": (
        "Shows which reader is in use, and whether OCR waits for indexing or runs beside it. "
        "CPU OCR gives cores back while Qdrant is writing or optimizing."
    ),
    "parallel_ocr": (
        "Turns on reading the next file while another file is indexed. "
        "This overlap is Experimental. "
        "Off, one file is read or indexed at a time. "
        "OCR waits until that file is stored, then the next file starts. "
        "On, CPU OCR reads the next PDF or picture while the GPU indexes. "
        "That overlap is still being worked out. "
        "The choice is saved and applies the next time you start."
    ),
    "ocr_worker_max": (
        "Sets how many OCR workers may run at once. "
        "The slider stops with two threads left free. "
        "The number is saved and the next page uses it, including a read that is already going. "
        "A long ZIM embed uses fewer workers while that embed is running. "
        "When nothing is embedding, this number is used again. "
        "Qdrant can still take workers back while it is writing. "
        "The reader also leaves cores that other programs are using."
    ),
    "zim_documents": (
        "Chooses whether files inside a ZIM are read after its pages. "
        "Off, a ZIM indexes its pages. "
        "PDFs, Word documents, and EPUBs inside it stay unread. "
        "Uploaded PDFs and pictures are still read. "
        "On, those files are listed while the pages are indexed. "
        "They are read after every ZIM's pages and every upload are stored. "
        "They are listed under Internal Zim Documents. "
        "That ZIM's bar there counts how many of its documents are stored. "
        "A PDF is read with OCR. "
        "A page that already has text is stored from that text unless OCR every PDF is on. "
        "The choice is saved and applies the next time you start. "
        "A ZIM that is already indexed stays as it is."
    ),
    "ocr_every_pdf": (
        "Chooses whether a PDF page that already has text is drawn. "
        "Off, a PDF page that already has text is not drawn. "
        "A page with no text is still read, and a picture is still read. "
        "On, every PDF page is drawn, including a page that already has text. "
        "The text layer is kept either way. "
        "The choice is saved. "
        "The next PDF uses it. "
        "A ZIM already being read keeps going until the next time you start."
    ),
    "ocr_quality": (
        "Sets how hard a PDF page or a picture is read. "
        "Low is 200 dpi. "
        "Medium is 300 dpi. "
        "High is 400 dpi for small print. "
        "A page that already has text is drawn when OCR every PDF is on. "
        "A PDF or picture that is not English is left out. "
        "The choice is saved and applies to the next file."
    ),
    "col_articles": (
        "Shows articles saved and how many are left. "
        "While a file is being indexed, this is articles saved in the knowledge base, and how many are left. "
        "During a ZIM's text or OCR pass, the right number is how many that pass still has left. "
        "Other rows show articles stored and the total when it is known. "
        "While OCR is reading a file, this is pages read and pages in the file."
    ),
    "col_art_min": (
        "Shows articles per minute for the file being indexed. "
        "The count is articles whose vectors have come back. "
        "A vector is a list of numbers. "
        "This moves before those articles are saved. "
        "While OCR is reading, this is pages per minute. "
        "Other rows stay blank."
    ),
    "col_chunks": (
        "Shows how many pieces are stored for this file. "
        "A long page is many chunks. "
        "A chunk is one piece of text from a page. "
        "While one article is still embedding, this counts chunks embedded so far."
    ),
    "col_chk_s": (
        "Shows chunks per second that have received vectors, for the file being indexed. "
        "A chunk is one piece of text from a page. "
        "A vector is a list of numbers. "
        "This moves while an embed call is still running."
    ),
    "col_size": "Shows the size of the file on disk.",
    "col_eta": (
        "Shows the time left for this file. "
        "The file being indexed uses its recent saved article rate. "
        "When nothing has been saved yet, it uses articles whose vectors have come back. "
        "A vector is a list of numbers. "
        "A file that is one article uses its piece pace while that article is embedding. "
        "While OCR is reading, this is the time left at the recent page rate. "
        "After Measure, a file with a known article count keeps the time left from its sample."
    ),
    "order": (
        "Chooses the order unfinished files are indexed in. "
        "The file already in progress keeps going. "
        "Prioritized files come next, in this same order. "
        "The list is the kb_uploads and zim folders, not this order. "
        "The choice is remembered after Turbo is closed. "
        "Changing this clears a queue you arranged, so this menu applies again."
    ),
    "queue": (
        "Shows the embed queue and the OCR queue. "
        "The left side is files waiting to be embedded. "
        "The right side is files waiting for OCR. "
        "Drag a waiting file to change what comes next. "
        "The file already being read or indexed stays put and keeps its progress. "
        "Index now still comes first. "
        "A saved queue is used before priority and before the Order menu. "
        "Prioritized files come before text that has finished OCR. "
        "That finished text comes before the other files. "
        "Changing Order clears that arrangement. "
        "Files that show up later follow that queue."
    ),
    "statistics": (
        "Shows library counts, file types, recorded speeds, inner documents, and one reading of the knowledge-base collection. "
        "The vector size is an estimate from the point count and the vector width. "
        "A vector is a list of numbers. "
        "Refresh reads those facts again. "
        "Opening this does not start indexing."
    ),
    "hide_finished": (
        "Hides files that are already indexed. "
        "A folder that only holds those files is hidden too."
    ),
    "measure": (
        "Indexes each file that has not been started for about five minutes. "
        "Priority files go first, then the next file. "
        "A file that already has progress keeps its time left and is left alone. "
        "Reading a PDF or picture with OCR happens first and does not count as those five minutes. "
        "Each sample starts at the recommended batch when Auto is on. "
        "It stays on the batch you set when Auto is off. "
        "The times left update from those samples. "
        "If a run is already going, indexing resumes afterward. "
        "Started while idle, this stops when the samples are done. "
        "Then index, while a measurement is already going, keeps indexing after those samples. "
        "Stop ends the pass."
    ),
    "then_index": (
        "Tells Turbo to keep indexing after the samples while a measurement is already going. "
        "This does nothing until Measure has started. "
        "It does not start a measurement and it does not restart the one that is running. "
        "The sample clock and the files already sampled stay as they are. "
        "Measure by itself still stops when it was started while nothing was running. "
        "Stop ends the pass."
    ),
    "index_now": (
        "Finishes the embed call already running, saves that file, and indexes this one next. "
        "Stored entries are kept."
    ),
    "priority": (
        "Marks this file to be indexed before files that are not marked. "
        "Marked files follow the selected order. "
        "A red asterisk sits to the left of the name. "
        "The mark is remembered after Turbo is closed. "
        "It is removed when that file finishes embedding, and when the index is deleted."
    ),
    "details": (
        "Shows saved facts for this file. "
        "The facts are size, location, dates, article and piece counts, slowest and fastest speeds, the last measured time left, and whether it is prioritized. "
        "These stay after Turbo is closed. "
        "A file that leaves the library is forgotten."
    ),
    "library_bar": (
        "Shows the share of the library finished, by file size, and the time left for what is left."
    ),
    "index_optimize": (
        "Shows that indexing is paused so a segment can be optimized. "
        "A segment is one part of the index on disk. "
        "The clock starts over each time a new pause begins. "
        "Qdrant does not report how far the segment build is. "
        "The bar moves without a percent."
    ),
    "stats": (
        "Shows the pace of the run. "
        "Articles per minute swing with page length. "
        "Chunks per minute is the steadier pace. "
        "A chunk is one piece of text from a page. "
        "Skipped pages had no text. "
        "Bad pages could not be read or parsed. "
        "A long page is indexed in full and stored as many chunks."
    ),
    "slider": (
        "Sets how many chunks the next embed call sends. "
        "A chunk is one piece of text from a page. "
        "Type a count and the next call uses it. "
        "This field is not a percent. "
        "It does not push past the safe call. "
        "Recommended sets the count to the safe call detected from the memory and CPU of the computer running Turbo. "
        "One embed server stays up. "
        "A call that is already running is left alone. "
        "The line under the buttons says whether finished calls are keeping up."
    ),
    "recommend": (
        "Sets the chunk count to the safe call for the computer running Turbo. "
        "A chunk is one piece of text from a page. "
        "That count is a start, not a maximum."
    ),
    "tune": (
        "Shows what recent embed calls say about this batch size. "
        "It follows how many pieces per second those calls finish while the embed server has work waiting. "
        "It compares paces only on the same kind of content and the same page length. "
        "It does not guess from the card. "
        "A segment rewrite is not something a larger batch will speed up. "
        "A segment is one part of the index on disk."
    ),
    "tune_auto": (
        "Moves the chunk count up or down when a nearby count is clearly faster. "
        "A chunk is one piece of text from a page. "
        "It tries that count between two stretches at the current one, and a tie stays put. "
        "After it settles, it waits a while before looking again. "
        "It steps down when the embed server fails the call, and does not climb while free card memory is low. "
        "A pace from another article length is not used. "
        "Another publication's pace is not a verdict. "
        "Auto can go above the old top, up to 512 chunks on a GPU. "
        "One embed server stays up. "
        "A call already running is left alone."
    ),
    "usage": (
        "Shows how many embed servers are running. "
        "Turbo keeps one. "
        "The line under that is how many OCR workers are reading. "
        "The chunk count for the next call is in the field beside Recommended. "
        "A chunk is one piece of text from a page."
    ),
    "keep": (
        "Stay on after the last file, and index new files as they arrive. "
        "Opening the window starts a session while this is on, even when the queue is empty. "
        "An ingest policy is the stored-file record rule NOMAD was using. "
        "Off returns that ingest policy to the value found at Start. "
        "When the run started on Manual, stock NOMAD does not start embedding. "
        "On keeps indexing files that arrive later."
    ),
    "start": (
        "Pauses NOMAD's file embedding and indexes from the saved place. "
        "This does not delete anything."
    ),
    "stop": (
        "Stops the embed that is already running and keeps the last article that was fully saved. "
        "This does not delete the index. "
        "When the run started on Manual, unfinished files are not handed back to stock NOMAD. "
        "The ingest policy returns to the value found at Start. "
        "An ingest policy is the stored-file record rule NOMAD was using. "
        "A half-finished file that started on Always stays Manual."
    ),
    "rescan": (
        "Reads the library again and refreshes this list. "
        "This does not pause NOMAD or start indexing."
    ),
    "export": (
        "Saves the log files for this knowledge index as one zip. "
        "Each day is its own file. "
        "The zip includes lines the log buttons are hiding."
    ),
    "log_help": (
        "Opens a window that explains the log lines Turbo writes on purpose. "
        "An unforeseen error still prints its own message."
    ),
    "delete": (
        "Removes stored knowledge points and ingest rows after you type DELETE. "
        "An ingest row is the stored-file record of what was saved. "
        "Indexing does not start. "
        "ZIM files and uploads stay on disk."
    ),
    "errors": (
        "Shows warnings and errors in the pane. "
        "Turning this off only hides them in the pane. "
        "The log file still records them."
    ),
    "info": (
        "Shows ordinary progress lines. "
        "Turning this off only hides them in the pane."
    ),
    "debug": (
        "Shows detail lines, including one line per article. "
        "The pane starts with these hidden. "
        "Turning Debug on shows them here. "
        "The log file still records them either way."
    ),
    "follow": (
        "Follows the newest log line when this is on. "
        "On jumps to the newest line and stays there, including when several lines arrive together. "
        "Scroll away to hold your place. "
        "That place stays until you return to the end or turn this on again. "
        "Off keeps the page where it is while new lines arrive."
    ),
    "log": (
        "Shows or hides the log text. "
        "The bar above this row sizes the list and the log. "
        "The controls stay against the top of that bar, and this row stays against the bottom. "
        "The window edges resize the whole window. "
        "The size, the place, and that bar are remembered."
    ),
    "project": "Opens this project's repository.",
    "nomad_repo": "Opens the Project NOMAD repository.",
    "version": (
        "Names this copy of Nomad TURBO Index. "
        "About names the Project NOMAD version it was tested with."
    ),
    "host": (
        "Shows or hides the host system graphs beside the pages. "
        "The vertical bar sets the width of that pane. "
        "Whether it is open, and that width, are remembered."
    ),
    "host_disk": (
        "Shows read and write for each disk indexing uses, and for the disk that holds the knowledge base. "
        "The blue line is read. "
        "The red line is write. "
        "A folder on its own disk is its own graph."
    ),
    "legend": (
        "Shows how to read the file list. "
        "Blue names are ZIM files. "
        "Amber names are files you uploaded. "
        "kb_uploads and zim open and close. "
        "The file being indexed stays above that tree. "
        "Drag a column edge to resize it. "
        "The bar above the log changes the list height. "
        "The controls stay under the list."
    ),
    "repair_page": (
        "Checks the library and the index, and can repair files that are gone. "
        "Scan checks the library and the index and changes nothing. "
        "Start repair removes index entries for library files that are gone. "
        "NOMAD keeps embedding until you press Start repair. "
        "Quick compares files, ingest rows, and checkpoints. "
        "An ingest row is the stored-file record of what was saved. "
        "Complete also lists sources in the index when Qdrant is answering. "
        "Start repair pauses file embedding, then deletes points for files that are gone. "
        "Points for a file that is still on disk stay there. "
        "The tray icon turns blue while a repair is running. "
        "Stop is here and in the tray. "
        "Optimize stuck segments rewrites an oversized or fully-deleted segment when that is safe. "
        "A segment is one part of the index on disk."
    ),
    "repair_quick": (
        "Compares files on disk with ingest rows and checkpoints. "
        "An ingest row is the stored-file record of what was saved. "
        "It deletes index points for ZIM and upload files that are gone."
    ),
    "repair_complete": (
        "Lists every source in the index, then deletes orphan points for missing library files. "
        "When a file is still on disk, it shows a count that disagrees. "
        "Those points stay in place."
    ),
    "repair_col_file": (
        "Shows the library file this row is repairing. "
        "Hover a row for the full path and the live spec."
    ),
    "repair_col_problem": "Shows why this file is in the list.",
    "repair_col_points": (
        "Shows points in the index when a complete repair listed them. "
        "Otherwise this is the piece count from the ingest row. "
        "An ingest row is the stored-file record of what was saved."
    ),
    "repair_col_progress": (
        "Shows how far this file's delete has got. "
        "The bar moves while this file is being deleted. "
        "It fills when the file is finished."
    ),
    "repair_col_status": (
        "Shows the repair state of this file. "
        "The words are Waiting, deleting, repaired, noted, failed, stopped, would delete, or report only."
    ),
    "repair_col_elapsed": (
        "Shows the time spent on this file. "
        "It updates while the delete is running."
    ),
    "repair_file_now": "Shows the file repair is working on right now.",
    "repair_file_bar": (
        "Shows progress of the file being repaired. "
        "The bar beside it is the whole repair or scan."
    ),
    "repair_overall_bar": (
        "Shows how far the whole job has got. "
        "During a scan, this is how far the check has got. "
        "During a repair, this is how many files are finished."
    ),
    "repair_stats": (
        "Shows live counts for the library, ingest rows, checkpoints, index sources, and what a repair would do. "
        "An ingest row is the stored-file record of what was saved."
    ),
    "repair_scan": (
        "Checks the library and the index without pausing NOMAD or deleting anything. "
        "Stop is checked between steps. "
        "Listing sources runs until Qdrant answers."
    ),
    "repair_start": (
        "Pauses NOMAD file embedding and repairs the index. "
        "The tray icon turns blue. "
        "The desktop icon stays the same."
    ),
    "repair_stop": (
        "Stops between files, or between scan steps. "
        "A delete that was already sent runs until the index finishes it. "
        "Listing sources runs until Qdrant answers. "
        "This does not delete the whole index."
    ),
    "repair_optimize": (
        "Rewrites stuck index segments when that is safe. "
        "A segment is one part of the index on disk. "
        "An oversized plain segment, or fully-deleted segments still on disk, can be optimized. "
        "This stays available when the file list is empty. "
        "It runs only when free space is at least twice the segment. "
        "It also waits until no optimization is already running. "
        "The in-memory search map has to fit in spare memory. "
        "Otherwise the index is left unchanged and the reason is shown. "
        "File embedding pauses only while this runs, then resumes. "
        "Points and the collection stay. "
        "The result is written to the log."
    ),
    "repair_optimize_bar": (
        "Shows whether Qdrant is optimizing. "
        "Already optimizing means a build is open and this button will not start another. "
        "Waiting for an update means Qdrant will not run until Optimize stuck segments sends one. "
        "Not started means the click was refused. "
        "The reason is on the status line and in the log. "
        "Qdrant does not report a percent for a segment build. "
        "A segment is one part of the index on disk."
    ),
    "qdrant_page": (
        "Shows how the knowledge-base collection stores vectors. "
        "A vector is a list of numbers. "
        "Distance stays cosine and each vector stays 768 numbers, which is what NOMAD search expects. "
        "NOMAD can search and embed either way. "
        "It sends ordinary floats, and Qdrant converts them on the way in."
    ),
    "qdrant_storage": (
        "Chooses how each number in a vector is stored. "
        "A vector is a list of numbers. "
        "Float32 stores each number in 4 bytes. "
        "Float16 stores it in 2 bytes, and search quality barely moves. "
        "A newer Qdrant also offers Turbo16, Turbo8, and Turbo4. "
        "Those keep a compressed copy as the vector itself. "
        "They still accept an ordinary float on write. "
        "uint8 is not offered. "
        "uint8 expects whole numbers from 0 to 255, and this embedder does not send those. "
        "Vectors are 768 numbers. "
        "The storage type cannot be changed on a collection that already exists. "
        "Apply deletes it and creates another, after you type DELETE. "
        "Points already stored are removed. "
        "Library files stay. "
        "A later delete of the index creates the collection again with the type saved here."
    ),
    "qdrant_quant": (
        "Turns on quantization, which keeps a smaller copy of each vector. "
        "Quantization keeps a smaller copy beside the original numbers. "
        "A vector is a list of numbers. "
        "The search reads that smaller copy, including from disk, so that walk is faster. "
        "It then scores the short result list again with the original numbers. "
        "NOMAD still sends the same search request, and Qdrant does the faster walk itself. "
        "Disk grows by about 768 bytes a point. "
        "Points stay. "
        "The copy is built when Qdrant indexes a segment. "
        "A segment is one part of the index on disk. "
        "Qdrant rebuilds segments in the background, so indexing may pause. "
        "With the vectors stored on disk, the smaller copy stays on disk too and is not pinned into RAM. "
        "Search reads it from disk. "
        "In-RAM vector storage would pin that copy even when this says it is not."
    ),
    "qdrant_graph": (
        "Puts the HNSW search map in memory unless this is on. "
        "HNSW is the search map the index walks. "
        "On disk uses less RAM and makes a search a little slower. "
        "Points stay. "
        "NOMAD does not care which place the map lives. "
        "Apply writes this now, on ahead of time or off at any time. "
        "Qdrant rebuilds the map in the background. "
        "The place is stored with the collection, so a newer Qdrant keeps it."
    ),
    "qdrant_vectors": (
        "Chooses where the original vectors are stored. "
        "A vector is a list of numbers. "
        "On disk keeps the smaller search copy on disk too, so it is not pinned into RAM. "
        "In memory pins that copy even when quantization says it is not. "
        "Quantization keeps a smaller copy beside the original numbers. "
        "Apply writes this now, on ahead of time or off at any time. "
        "Points stay. "
        "Qdrant rebuilds segments in the background. "
        "A segment is one part of the index on disk. "
        "Search then reads the smaller copy from disk."
    ),
    "qdrant_vectors_auto": (
        "Moves the vectors to disk when spare memory cannot hold the smaller copy. "
        "A vector is a list of numbers. "
        "This is on by default. "
        "Indexing moves the vectors to disk once spare memory cannot hold that copy. "
        "It does not move them back. "
        "Turn this off to keep the vectors where you put them. "
        "Vectors on disk still applies immediately. "
        "Leaving this on and turning the vectors off lets indexing turn them on again when memory is short."
    ),
    "qdrant_graph_auto": (
        "Moves the search map to disk when spare memory cannot hold it. "
        "This is off by default. "
        "The map is small next to the smaller number copy. "
        "When this is on, indexing moves the map to disk once spare memory cannot hold it. "
        "It does not move the map back. "
        "Graph on disk still applies immediately. "
        "Leaving this on and turning the graph off lets indexing turn it on again when memory is short."
    ),
    "qdrant_apply": (
        "Writes these storage choices. "
        "A storage-type change deletes the collection after you type DELETE, then creates an empty one. "
        "Indexing does not start. "
        "Quantization, where the vectors live, and the map location change the live collection and keep the points. "
        "Quantization keeps a smaller copy beside the original numbers. "
        "A vector is a list of numbers."
    ),
    "models_page": (
        "Shows the models the assistant can talk with. "
        "Pick one, change how it is named and how it answers, then Save. "
        "The line under the title is how many are installed."
    ),
    "models_list": (
        "Picks the model to look at. "
        "The list follows the order set with Change order. "
        "The top model there is first here. "
        "Hidden models, the tasks helper, and the benchmark stay in that order on this page. "
        "They stay out of the assistant menu."
    ),
    "models_refresh": (
        "Reads the installed models again. "
        "Use this after a model is installed or deleted somewhere else. "
        "Refresh does not change any settings."
    ),
    "models_detail": (
        "Shows the file's own name, how many parameters it has, how tightly it was packed, and how big it is on disk. "
        "Q2_0 is a small pack and a little less exact. "
        "Q4 and Q8 are larger and closer to the original. "
        "The menu name can be friendlier. "
        "This line stays the file's own name."
    ),
    "models_in_use": (
        "Says when the assistant is set to this model right now. "
        "Deleting it moves the assistant to the next model that is still shown."
    ),
    "models_name": (
        "Sets the words people see in the assistant's model menu. "
        "The file's real name stays the same, so updates still find it. "
        "Keep it short enough to read in the menu. "
        "At most 80 characters, on one line."
    ),
    "models_show": (
        "Chooses whether people can pick this model in the assistant. "
        "On, people can pick this model in the assistant. "
        "Off, it stays installed here and stays off that menu. "
        "Hiding it leaves the file on disk. "
        "The tasks helper and the benchmark stay off the assistant menu either way."
    ),
    "models_order": (
        "Opens every model on this page. "
        "Drag a row up or down. "
        "The top row is first. "
        "The assistant menu uses that same order. "
        "Hidden models, the tasks helper, and the benchmark stay out of that menu. "
        "On this page they sit where you leave them. "
        "Save on one model does not change this order."
    ),
    "models_chat": (
        "Marks this as a model people talk to. "
        "It can appear in the assistant menu when Show is on. "
        "Use this for a normal chat model."
    ),
    "models_tasks": (
        "Marks this as the small helper that writes chat titles and short suggestions. "
        "People never pick it. "
        "Only one model has this job, and it should stay small so it does not crowd the card. "
        "A large model is refused. "
        "Another model has to take this job before this one can return to chat."
    ),
    "models_job": (
        "Chooses whether this model is for chat or for the hidden helper. "
        "Chat is a model people talk to. "
        "Tasks is the small hidden helper for titles and suggestions. "
        "Only one model is the helper. "
        "The benchmark stays on Llama 3.1 8B."
    ),
    "models_think": (
        "Chooses whether this model thinks before it answers. "
        "Thinking is the model working through the question before the answer. "
        "A careful answer takes longer. "
        "Pick one of the three. "
        "Chat decides follows the switch in the assistant. "
        "On always thinks. "
        "Off answers right away. "
        "A model that cannot think leaves these grey."
    ),
    "models_think_follow": (
        "Follows the thinking switch in the assistant for this model. "
        "Chat decides is this choice. "
        "Switch that on and this model thinks. "
        "Switch it off and this model answers right away. "
        "This is the usual choice. "
        "Someone who already turned thinking on or off for this model in their own browser keeps that choice."
    ),
    "models_think_on": (
        "Makes this model think before it answers, even when the assistant switch is off. "
        "The answer is more careful. "
        "The wait is longer. "
        "Someone who already turned thinking off for this model in their own browser keeps that until they switch it."
    ),
    "models_think_off": (
        "Makes this model answer right away and skip the working-out, even when the assistant switch is on. "
        "That is faster. "
        "The answer can be less careful. "
        "Someone who already turned thinking on for this model in their own browser keeps that until they switch it."
    ),
    "models_photos": (
        "Shows whether this model can see a picture. "
        "Photos: yes means a picture sent to this model can be seen by it. "
        "Photos: no means the model only reads text. "
        "This comes with the file. "
        "A projector install is what adds pictures to a text file. "
        "This page cannot switch it by itself."
    ),
    "models_tools": (
        "Shows whether this model can call helpers while it answers. "
        "Tools: yes means the model can call helpers, such as search, while it answers. "
        "Tools: no means it only answers from the question. "
        "This comes with the file. "
        "This page cannot switch it."
    ),
    "models_context": (
        "Sets how much of the conversation this model holds at once. "
        "A bigger number remembers more of the chat and the library. "
        "It also uses more of the card, so a long chat can get slower or fail to load. "
        "The model has its own maximum. "
        "NOMAD has a cap, shown in the sentence. "
        "This page leaves that cap alone. "
        "The card has to hold the weight file and the conversation together. "
        "It keeps a spare fifth. "
        "A bigger file leaves less room, so its list stops sooner. "
        "A small packed file can go higher. "
        "Auto lets NOMAD pick. "
        "A number is saved on the model. "
        "A number already saved above the fit can still appear in the list. "
        "Save tells chat to use that number, even when the weight file looks too big. "
        "Auto lets chat size it from the file again. "
        "A NOMAD update forgets that instruction. "
        "Save once more, and chat closes for a few seconds while it is put back. "
        "A quiet card is unused conversation room. "
        "The room is taken when the chat fills up."
    ),
    "models_temperature": (
        "Sets how surprising the next word is. "
        "The range is from 0 to 2. "
        "A low number, such as 0.2, stays with the obvious wording. "
        "Answers stay steady, and they can get repetitive. "
        "A higher number, such as 1.2, tries less likely words. "
        "Answers vary more, and they can wander or make things up. "
        "Many chats sit near 0.7. "
        "This is saved on the model and used when someone talks to it. "
        "Titles and suggestions ignore it. "
        "An empty box leaves the current number as it is."
    ),
    "models_top_p": (
        "Sets how far down the likely words the model may look. "
        "The range is from 0 to 1. "
        "It lines the words up from most likely to least. "
        "It keeps going until their chances add up to this number. "
        "A small number, such as 0.5, stays with the sure words. "
        "Answers sound confident, and they can be plain. "
        "A high number, such as 0.95, lets in more unusual words. "
        "Answers can be richer, or less reliable. "
        "1 keeps almost every word in play. "
        "This is saved on the model. "
        "An empty box leaves the current number as it is."
    ),
    "models_top_k": (
        "Sets how many words are even allowed to be next. "
        "Use a whole number from 0 to 200. "
        "20 means only the 20 most likely words can be chosen, which keeps answers on topic. "
        "A larger number lets rarer words in. "
        "Answers can sound fresher, or drift off. "
        "0 turns this limit off. "
        "This is saved on the model. "
        "An empty box leaves the current number as it is."
    ),
    "models_min_p": (
        "Sets the smallest chance a word needs before it can be picked. "
        "The range is from 0 to 1. "
        "A higher number, such as 0.1, drops the weak words. "
        "Answers get tighter, and less playful. "
        "0 lets even unlikely words through. "
        "Type 0 to turn that floor off. "
        "An empty box does not mean 0. "
        "It leaves the current number as it is. "
        "This is saved on the model."
    ),
    "models_advanced": (
        "Sets how the program reads this model's reply, including a thinking section when it has one. "
        "Leave this closed unless a model card gives you the names. "
        "A wrong name can scramble the answer. "
        "Empty leaves the current names in place. "
        "A new file does not copy these from the model that is selected."
    ),
    "models_renderer": (
        "Sets how the model lays out its reply, including the thinking part when it has one. "
        "The model maker names this. "
        "A wrong name can mix the scratch work into the answer. "
        "Empty leaves the current name in place."
    ),
    "models_parser": (
        "Sets how the program splits the reply into the thinking part and the answer people read. "
        "A wrong name can hide the answer or show the scratch work as the reply. "
        "Empty leaves the current name in place."
    ),
    "models_save": (
        "Writes the menu name, Show, thinking, and the job. "
        "The order is the Change order window. "
        "Context, temperature, top p, top k, and min p are written when you changed them. "
        "Those wait while indexing is running. "
        "The menu name can still be saved. "
        "A save that only changes the menu does not load the model onto the card."
    ),
    "models_test": (
        "Asks this model two short questions so you can see that it answers. "
        "One is with thinking off. "
        "When the model can think, another is with thinking on. "
        "The model is unloaded when the test ends, so the card is free again. "
        "This waits while indexing is running."
    ),
    "models_delete": (
        "Deletes this model from the disk after you confirm. "
        "The space comes back. "
        "The embedding model, the benchmark, and the current tasks helper stay until another model takes the tasks job. "
        "If people were chatting with this model, the assistant moves to the next one that is still shown. "
        "This waits while indexing is running."
    ),
    "models_install": (
        "Adds a model from a library tag or from weight files on this computer. "
        "Use a library tag to download one Ollama already knows, or add one or more weight files from this computer. "
        "Fill in one of those. "
        "A library tag can update a model you already have. "
        "A file from disk needs a new name. "
        "The size is shown before anything is downloaded, when it can be read. "
        "This waits while indexing is running, because a download would share the card."
    ),
    "models_tag": (
        "Names a model from the Ollama library, such as gemma4:12b. "
        "Install downloads that model. "
        "The same name as one you already have updates that model and keeps its menu settings. "
        "Leave this empty when the model is a file on disk."
    ),
    "models_gguf": (
        "Adds the weight files for one model. "
        "A GGUF file is the packed weights the model runs. "
        "Add one file, or every piece of a split model, or an extra table that belongs with those weights. "
        "Each file keeps the name it was published with. "
        "The picture file stays in the projector box. "
        "Fill this in or a library tag, one of them. "
        "A file from disk needs a new name that is not already installed."
    ),
    "models_gguf_browse": (
        "Adds one or more GGUF weight files from this computer. "
        "A split model needs every piece. "
        "Add can be used again for a file in another folder. "
        "Remove drops the selected file. "
        "A GGUF file is the packed weights the model runs."
    ),
    "models_projector": (
        "Adds an optional second file that lets a text model look at pictures. "
        "The GGUF file is the packed weights. "
        "The projector turns a photo into something that model can read. "
        "The file is often named mmproj or projector, and it has to be the one published for this same model. "
        "A matching projector is what turns Photos on. "
        "A projector from a different model can load and then describe the picture badly. "
        "Leave this empty for a text-only model, and when the library tag already includes pictures."
    ),
    "models_projector_browse": (
        "Picks the projector file that matches the weight file. "
        "This is the picture add-on, not the weights."
    ),
    "models_new_name": (
        "Sets the name Ollama will store a disk file under, such as my-model:27b. "
        "It has to be a new name. "
        "Spaces and brackets are refused. "
        "The friendly menu name is the other box, after the install. "
        "A library download keeps the library tag as its name, so this box is for a weight file."
    ),
    "models_fork": (
        "Allows a packed file that needs a modified copy of Ollama. "
        "Some packed files need that modified copy. "
        "Names with PQ2_0, PTQ1_0, or MTP are those files. "
        "The usual Ollama will take the file and then run it wrong. "
        "Check this only when this computer is already running that modified copy. "
        "The install waits until the box is checked."
    ),
    "models_embed": (
        "Names the small model indexing uses to turn pages into search data. "
        "It is not a chat model, so it is kept out of the list. "
        "Replacing it would make the knowledge base that is already stored stop matching."
    ),
    "models_remote_search": (
        "Lets chat search your library while NOMAD talks to another AI server, such as LM Studio. "
        "On, answers can use your library and name their sources. "
        "Chat still comes from that server. "
        "Turbo also tells NOMAD which models read pictures, when the server reports it. "
        "The cost is that local Ollama stays running and the small search model uses some memory. "
        "Off, NOMAD talks to that server directly again. "
        "Switching restarts NOMAD for a few seconds. "
        "The switch is greyed out until a remote AI server is set up in NOMAD. "
        "Servers that need an API key do not work, because NOMAD has no place to enter one."
    ),
}

# Tips for the surface the user is looking at. Chrome is the header and the log,
# which stay on screen with every page. The same string is the hover tip.
SURFACE_TIPS: dict[str, tuple[str, ...]] = {
    "chrome": (
        "show_explanations",
        "host",
        "order",
        "hide_finished",
        "version",
        "project",
        "statistics",
        "qdrant",
        "activity",
        "errors",
        "info",
        "debug",
        "follow",
        "log",
        "log_help",
        "export",
    ),
    "index": (
        "legend",
        "index_optimize",
        "col_file",
        "col_type",
        "col_status",
        "col_progress",
        "col_articles",
        "col_art_min",
        "col_chunks",
        "col_chk_s",
        "col_size",
        "col_eta",
        "library_bar",
        "stats",
        "tune",
        "slider",
        "recommend",
        "usage",
        "tune_auto",
        "keep",
        "start",
        "stop",
        "rescan",
        "delete",
        "measure",
        "then_index",
        "ocr_quality",
        "index_now",
        "priority",
        "details",
        "qdrant_gate",
    ),
    "repair": (
        "repair_page",
        "repair_quick",
        "repair_complete",
        "repair_col_file",
        "repair_col_problem",
        "repair_col_points",
        "repair_col_progress",
        "repair_col_status",
        "repair_col_elapsed",
        "repair_file_now",
        "repair_file_bar",
        "repair_overall_bar",
        "repair_stats",
        "repair_scan",
        "repair_start",
        "repair_stop",
        "repair_optimize",
        "repair_optimize_bar",
        "qdrant_gate",
    ),
    "settings": (
        "parallel_ocr",
        "ocr_worker_max",
        "zim_documents",
        "ocr_every_pdf",
        "settings_index",
        "settings_ocr",
        "settings_install",
        "settings_engine",
    ),
    "qdrant": (
        "qdrant_page",
        "qdrant_storage",
        "qdrant_quant",
        "qdrant_vectors",
        "qdrant_vectors_auto",
        "qdrant_graph",
        "qdrant_graph_auto",
        "qdrant_apply",
    ),
    "models": (
        "models_page",
        "models_list",
        "models_refresh",
        "models_detail",
        "models_in_use",
        "models_name",
        "models_show",
        "models_order",
        "models_chat",
        "models_tasks",
        "models_job",
        "models_think",
        "models_think_follow",
        "models_think_on",
        "models_think_off",
        "models_photos",
        "models_tools",
        "models_context",
        "models_temperature",
        "models_top_p",
        "models_top_k",
        "models_min_p",
        "models_advanced",
        "models_renderer",
        "models_parser",
        "models_save",
        "models_test",
        "models_delete",
        "models_install",
        "models_tag",
        "models_gguf",
        "models_gguf_browse",
        "models_projector",
        "models_projector_browse",
        "models_new_name",
        "models_fork",
        "models_embed",
        "models_remote_search",
    ),
    "queue": (
        "queue",
        "col_file",
        "col_type",
        "col_status",
        "col_progress",
        "col_articles",
        "col_art_min",
        "col_chunks",
        "col_eta",
    ),
    "about": (
        "project",
        "nomad_repo",
        "version",
    ),
    "statistics": ("statistics",),
    "host": (
        "host",
        "host_disk",
    ),
}

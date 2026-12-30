# Changelog

## 1.4.0

### Major

- Indexing keeps the embed server fed. Pages are prepared ahead, duplicate checks are faster, and a few short calls stay on the server. Very large batches no longer slow newer embed servers. The server runs up to 16 chunks side by side, and Turbo measures once how many chunks of each length it handles best. Stored text and vectors are unchanged. The next Start loads this.

### Moderate

- **Models** has a **Library search with a remote AI server** switch. It works with any remote AI server NOMAD can use, such as LM Studio, llama.cpp, vLLM, or another Ollama. On, chat stays on that server and library search uses the local embedding model. Turbo starts a small router container, `nomad-turbo-search`, runs a test search, and restarts NOMAD. The router keeps running after Turbo closes and after a reboot. It also tells NOMAD which models read images when the server reports that. Off puts the original address back. `nomad-turbo remote-search on|off|status` does the same from a terminal. Turbo can now open while NOMAD has its local Ollama stopped for a remote server. Reopen Turbo once so the open window shows the switch.
- Turbo shares the GPU. It slows down while another program, such as a chat model, is computing on the same card and speeds back up when that program is quiet. A failed embed server, or one on a nearly full card, comes back in a smaller shape. The next Start loads this.
- **Auto** compares a nearby batch size with the current one on the same content, moves either way only for a clear gain, and rests after it settles. The next Start loads this. Reopen Turbo once to see the new tips.
- **Models** opens Change order for the whole list. Drag a row to move it. The number box is gone. A weight install can add several GGUF files, such as the pieces of a split model or an extra table, and the projector stays its own file. Reopen Turbo once so the open window shows this.

### Minor

- Opening Turbo while the embed queue is still paused shows a progress window. It counts the file records being put back, and a second click raises that same window. The indexing window opens when that finishes. Closing the progress window does not stop it. Close the window and click the desktop icon once so the next open uses this.
- Opening Turbo rewrites the chat menu only when the local model dropdown needs that change. A page that already matches is left alone. When NOMAD is using a remote AI API, the chat page is left as it is and the open does not log a menu error. Reopen Turbo once so the open window uses this.
- **Stay on** starts a session when the window opens and keeps it watching, even when the queue is empty. **Stop** still ends that session. Opening the window again starts a new one. Reopen Turbo once so the open window uses this.
- Checked against Project NOMAD 1.37.0, the image `ghcr.io/crosstalk-solutions/project-nomad:v1.37.0`. Stock search, the Manual handoff, the ZIM dirent seek, the chrome list, and the ZIM chunk hash match that image. The About page names that release. New points carry `text_hash`. The chat menu patch matches the 1.37.0 dropdown, and the context reader matches the remote-backend window. The next Start loads the hash and the indexes. Reopen Turbo once so the open window uses the menu and context readers.

## 1.3.4

### Moderate

- **Queue** sits after Models. The header button is gone. The left side is files waiting to be embedded and the right side is files waiting for OCR. Drag a waiting file to change what comes next. The file already in progress stays put. A saved queue, Index now, and the 200-file cap stay as they are. Reopen Turbo once so the open window shows the page.
- **Statistics** is on the header, to the left of the version. The window shows library counts, file types, the fastest and slowest recorded speeds, inner documents, and one reading of the knowledge-base collection. The vector size is an estimate from the point count and the vector width. Refresh reads those facts again. Reopen Turbo once so the open window shows the button.

### Minor

- Stop during a ZIM document read kills the OCR process. It used to close the process output first, and that close waited until the file finished, so the OCR kept running. The next Start loads this. A Stop that is already stuck still needs that reader removed once.
- While nothing is embedding, OCR uses the worker number from Settings. A long ZIM embed still uses fewer workers, and only while that embed is running. Qdrant can still take workers back while it is writing, and the reader still leaves cores other programs are using. The next Start loads this.
- A PDF page larger than the pixel cap is drawn with Poppler at the size that fits that cap. The old draw asked Ghostscript for the full quality dpi and scaled the bitmap afterwards. On a large vector sheet Ghostscript still fills a temporary file at the capped dpi, because that resize never reaches it. A page that still does not finish is drawn once more, smaller, and then left out. The next PDF loads this. A read already open keeps the draw it started with.
- Checked against Project NOMAD 1.35.3, the image `ghcr.io/crosstalk-solutions/project-nomad:v1.35.3`. Stock search, the Manual handoff, the ZIM dirent seek, and the chrome list match that image. The About page names that release.

## 1.3.3

### Moderate

- **Models** sits after Qdrant. It installs an Ollama library tag or a local GGUF, names the assistant menu, and sets thinking, context, and sampling for each model. A new model stays off the menu until Show is turned on. Install, test, and delete wait while indexing is running. A menu name can still be saved. Reopen Turbo once so the open window shows the page. A NOMAD update restores the stock menu until Turbo is opened again.

### Minor

- **Models** puts thinking on three buttons: Chat decides, On, and Off. Each button has its own tip. Chat decides follows the thinking switch in the assistant. The context sentence says the list stops at what fits beside the weight file. Reopen Turbo once so the open window shows this.
- **Models** explains each control in a tooltip, including what temperature, top p, top k, min p, and a projector do to an answer. The model list follows the order numbers. Hidden models, the tasks helper, and the benchmark sit at the bottom. Reopen Turbo once so the open window shows this.
- **Models** reads the model list with the request Ollama accepts. The page uses the width of the window: the model sits on the left and Install sits beside it. Empty lines stay hidden. Reopen Turbo once so the open window shows this.
- A ZIM checkpoint keeps the dirent of the last saved page beside its path. The next time that file is opened, the reader seeks to that entry and checks the path. The archive stays open. A checkpoint that only has a path still walks forward once, and that walk records the dirent. Stop, then Start. The next Start loads this reader. The window can stay open.
- The About page names Project NOMAD 1.35.2. The repository front page is the short landing page. The FAQ, the comparison with stock NOMAD, the window, the log, and Repair are their own pages.

## 1.3.2

### Moderate

- **Qdrant** sits beside Settings. Opening the page reads the knowledge-base collection. Storage is Float32 or Float16. A Qdrant that reports 1.20 or newer also lists Turbo16, Turbo8, and Turbo4. uint8 is not offered. The quantization add-on and Graph on disk change the collection that is already there and keep the points. A storage-type change asks for DELETE, removes the collection, and creates an empty one. Indexing does not start, and ingest stays on Manual. Until Apply is pressed, deleting the index still creates Float32. Hover each control for what it does. Reopen Turbo once so the open window shows the page.

### Minor

- A segment with no status file is counted from the width of the stored vector. Float16 is two bytes a number, so that count stays the number of vectors.
- The quantization tip says the graph walk is faster. NOMAD still sends the same search request, and Qdrant uses the smaller copy on its own. Reopen Turbo once so the open window shows that tip.

## 1.3.1

### Moderate

- Stop ends the embed that is already running. Articles already saved stay saved. A slice that was still being written is stored the next time that file runs, and those points keep the same ids. A chunk the embedder rejects no longer piles another full batch onto the waiting list, and adding an article does not recount every chunk already waiting. Reopen Turbo once so the open window uses this.

## 1.3.0

### Major

- **ZIM documents** on the Settings page stays off until it is turned on. Off, a ZIM indexes its pages. PDFs, Word documents, and EPUBs inside it stay unread. Uploaded PDFs and pictures are still read. On, the page walk records those inner files and does not copy them out. They are read after every ZIM's pages and every upload are stored. A new ZIM or a new upload is indexed before the next inner document. The file list shows them under zim, in Internal Zim Documents, then the ZIM name, then the path inside the ZIM. That ZIM's bar is how many of its documents are stored. While the list is still growing, the row shows how many have been found. Pictures and plain text inside a ZIM stay unread. A ZIM that is already indexed stays as it is until it is walked again. The choice is saved and applies the next time indexing starts. Reopen Turbo once so the open window shows the button.

### Moderate

- **OCR every PDF** on the Settings page stays off until it is turned on. Off, a PDF page that already has text is not drawn. A page with no text is still read, and a picture is still read. On, every PDF page is drawn at the OCR quality already chosen. The text layer is kept either way. The choice is saved. The next PDF uses it. A ZIM already being read keeps going until the next time indexing starts. Reopen Turbo once so the open window shows the button.
- **OCR workers** on the Settings page, under Parallel OCR, is a slider and a number for how many workers OCR may use. The top leaves two threads free. That top is the usual amount. A lower number is saved and the next page uses it, including a read that is already going. Qdrant can still take workers back while it is writing. Reopen Turbo once so the open window shows the control.
- A PDF or picture that is not English is left out of OCR and embedding. The text layer is checked before a page is drawn. A scan with no text layer is read for one page, and the rest is left unread when that page is not English. A page too short to judge is kept. An English page in a mixed file is still read. Web pages and markdown are still embedded.
- Each embed request sends 2048 chunks, then the file row moves. The next articles are read while that request is running. The next request can be embedded while the chunks already embedded are stored. A further embed waits for that store. The tuned batch size is unchanged. The next time indexing starts uses this.
- An embed call that times out is cut in half until one chunk is left. That chunk counts as bad, and the file continues. The file is not marked failed for that timeout. Three such chunks in a row, with nothing embedded between them, means the embedder is not answering. The file stays unfinished and is tried again. A chunk the embedder refuses is cut in half and the text is kept. The log names the token count and the limit. A chunk that can no longer be cut counts as bad. The next time indexing starts uses this.
- While a file is being embedded, the faded bar is chunks that already have vectors and the solid bar is what is saved. The label is the saved percent, then the processed percent. chk/s and art/min count that work as the vectors come back, including during a long embed call. The stats line still counts chunks after they are saved. Reopen Turbo once so the open window shows the bars.
- Plain-text files of about 256 KiB or less share one embed pass, up to about 1 MiB of text. Each file is still stored under its own path and is finished only when its own text is stored. A ZIM, a PDF, a picture, and a larger text file stay alone.
- Measure reads a PDF page count from the file, and a ZIM's document sizes and PDF page counts from its directory. It does not draw a page to do that. A file that has not been started can keep an ETA from that count. A count that cannot be read stays unknown.
- The Index page keeps painting while embed and OCR are working. That work runs in its own process, so a stall there does not freeze the window. Stop still updates the knowledge-base records before the file list moves, and the status line says so. Reopen Turbo once so the open window uses this.
- A second embed sequence stays when long calls are at least as fast as one sequence. Three long calls at each width keep the faster width for the rest of the run. A later file does not reload the model to measure again. A restart that fails leaves the server on one sequence.
- A later copy of a long article that is almost the same text is not stored again. A clearly different article is still stored.
- When a newer edition of a file replaces an older one, points for the old path are deleted. The new file is indexed on its own. Other files stay.

### Minor

- **Parallel OCR** is on the Settings page, with **OCR workers** and **ZIM documents**. It is still experimental and off until it is turned on. Reopen Turbo once so the open window shows it there.
- The Qdrant line under the page switch is colored, and the line under it says what Turbo is doing when the file list is still. Green is indexing or idle. Blue is a pause that is still working, including Stop while it updates the knowledge-base records. Amber means leave Qdrant running. Red needs attention. Reopen Turbo once so the open window shows the lines.
- Text that has finished OCR no longer jumps ahead of a prioritized file. Prioritized files stay first, in the selected order. Finished OCR comes next. The other files follow the Order menu. Index now, and a queue you dragged, still come first. A finished OCR read also waits while a ZIM still has pages coming and a prioritized file is next.
- A ZIM whose pages are stored and whose PDFs are still waiting says Waiting OCR. The stored state stays partial, so it stays in the list. It is purple only while one of those PDFs is being stored. Reopen Turbo once so the open window shows that word.
- The stats line shows Skipped and Bad while a run is going. Those totals stay for the current knowledge index and are cleared with the log files. Details for a ZIM also shows skipped articles, bad articles, and how many of its documents were read with OCR. Reopen Turbo once so the open window shows them.
- Each side of **Queue** shows the next 200 waiting files, and the caption says how many are waiting in all. A drag still applies to the files past that window. Reopen Turbo once so the open window shows the shorter list.
- Deleting the knowledge index clears the OCR export queue, the same way it clears the log files. A confirmed missing collection clears that queue too. An export older than the current collection is cleared when Turbo starts. A Qdrant timeout leaves the queue in place.

## 1.2.1

### Moderate

- **Parallel OCR** on the Index page is experimental and stays off until it is turned on. Off, one file is read or indexed at a time. A PDF or picture is read, then stored, before the next file starts. A ZIM stores its pages, then reads its PDFs one at a time. On, and when OCR is on the CPU and indexing is on a GPU, CPU OCR reads the next PDF or picture while that GPU indexes. The GPU is not interrupted. The choice is saved and applies the next time indexing starts. Reopen Turbo once so the open window shows the button.
- **Queue** on the header opens the embed queue and the OCR queue beside the Index page. The left side is files waiting to be embedded. The right side is files waiting for OCR. Drag a waiting file to change what comes next. The file already being read or indexed stays put and shows the same progress as the file list. Index now still comes first. A saved queue is used before priority and before the Order menu. Changing Order clears that arrangement. With Parallel OCR off, both sides are one waiting list: a PDF or a picture is on the right, and a drag on either side rewrites that list. With Parallel OCR on, the right side is the OCR lane, including a PDF found in a ZIM, and text that has finished OCR waits on the left. The arrangement is saved and is used the next time indexing starts, including a headless start. Reopen Turbo once so the open window shows the button.

### Minor

- While a ZIM still has pages coming, the GPU stays on those pages. A pause of a few seconds does not send it off to embed a finished OCR read. After the walk has been quiet for half a minute, one finished read is embedded, then the walk is checked again.
- A ZIM whose pages are stored and whose PDFs are still waiting shows as partial. It is purple only while one of those PDFs is being stored.
- A PDF copied out of a ZIM that is no longer on disk is left unread once. Later files do not warn about that copy again.

## 1.2.0

### Major

- **Settings** chooses CPU or a card for indexing, and CPU or a card for OCR. Indexing on a card is an NVIDIA card, and that choice is used the next time you start. OCR can use an NVIDIA, AMD, or Intel card, and that choice is used for the next file. The program picks the reader for the card: official PaddleOCR or the third-party build for compute capability 12.0 when that build runs, EasyOCR on an NVIDIA card otherwise, ONNX Runtime on AMD, or OpenVINO on Intel. Two different devices can read and index at the same time. CPU OCR runs beside GPU indexing. It keeps a couple of cores while Qdrant is writing, one core while Qdrant is optimizing, and none when Qdrant refuses a write. A quiet collection gives the cores back. The same device does not do both at once.
- **OCR** on the Index page is Low, Medium, or High. Medium is the saved default. Low draws a page at 200 dpi, caps the long side at 4000 pixels, and skips a page that already has a text layer. The width-2000 shrink stays on Low. Medium draws every page at 300 dpi with an 8000 pixel cap. High draws every page at 400 dpi with a 12000 pixel cap. Medium and High do not shrink the width to 2000. The text layer is kept. An OCR spelling within one edit of a layer word is dropped. A word the dictionary does not know is kept. A page with no text layer is corrected only when one dictionary word is a single edit away. The word list ships with Turbo. Nothing is downloaded to correct a spelling.
- A ZIM indexes HTML first, then EPUBs and Word documents, then PDFs. The file bar is green for HTML, blue for other text, orange while a page is recognized, and purple while that recognized text is stored. Map tiles, pictures, plain text, and a short README are left out. A long README is indexed. A PDF whose text layer already matches an indexed article is not drawn. A second copy of a long passage is not stored again. A later copy of a long article is dropped. HTML is indexed first, so that copy is the one that stays. OCR text is not written back into the file or the ZIM. Uploaded pictures are still read. This is upstream pull request 1536. The page is still drawn once from its page box, so the aspect ratio stays. That draw is upstream pull request 1567, and Medium and High are the dpi follow-up.
- Upstream pull request 1570 is covered. Each stored chunk is still the section text. The embedder also reads the document name, and the section heading when that heading is a different name. A recipe section is `Title > Ingredients`. A file with no section heading, including a picture and a plain upload, uses the file name once. A PDF page is `name > page 4` or `name > pages 5-7`. A heading that would crowd the chunk splits the chunk. The stored words stay whole. A page with one real section keeps that heading. The heading is on every chunk of the section, and a table on that page keeps its rows. A page with no real section is still one block. A heading under References, See also, or the other chrome names is still left out.
- When OCR is on the CPU and indexing is on a GPU, the next PDF or picture is read while the GPU indexes the file it already has. The GPU is not interrupted. A read that finishes waits, and those files are indexed before the next file that is not a PDF or picture. Both files stay above the list. Finished reads stay in memory until the text reaches about a quarter of system memory. Further finished reads wait in a temporary file, which is removed when that text is stored or when the run stops. Reading still stops at a file that is not a PDF or picture. GPU OCR still reads and indexes one file at a time. The choice is fixed when a run starts. Uploaded PDFs and pictures start in the OCR queue. A PDF found in a ZIM goes to the front of that queue, ahead of uploads that have not been started. OCR keeps running while the GPU embeds. Text that has finished OCR is embedded after the current ZIM, before the next ZIM. A markdown file or other plain upload is not read by OCR. It stays in the embed list and is indexed when the GPU reaches it.

### Minor

- While OCR is reading, Articles shows pages read and pages in the file, and art/min shows pages per minute. A finished OCR page is a debug log line. Other OCR lines stay info. The line under the embed-server count is how many OCR workers are reading.
- A PDF, picture, or other file that is not a ZIM fills Progress, Articles, Chunks, chk/s, and ETA while it is indexing. Those follow the chunks of its one article. art/min stays blank until an article rate exists.
- **Delete index** reloads the progress code before it reloads the indexer. A window left open from before that name existed accepted DELETE and then stopped, and the collection stayed. The collection is still removed only after DELETE is typed. Reopen Turbo once so the open window picks up this fix.
- **Delete index** stays clickable when the knowledge index is already gone. A missing collection had been treated as a write still in progress, which left the button grey. A collection that is busy writing still keeps the button off. Start indexing stays off until the collection answers.
- **Install GPU reader** on the Settings page downloads PyTorch and EasyOCR into the home folder. GPU OCR stays off until that download finishes and a small check on the card succeeds. The reader is not shipped inside Turbo. The English models download the first time a page is read.
- A card is labeled with the product name the graphics driver reports. A raw PCI id, or a processor name standing in for an integrated chip, is shown as that vendor's GPU. Two cards with the same name keep the bus address.
- The OCR log names the reader and the device. While a GPU reader is in use, the line counts pages being drawn. It does not call those the Tesseract workers.
- The file progress bar draws its percent on the bar, including while a page is being read.
- While OCR is reading, ETA uses the page rate. It stays on measuring until that rate exists.
- While a ZIM is walked, the count of PDFs inside it that are waiting for OCR is shown as each one is found. That count is complete once the walk has seen the file. When OCR is on the CPU and indexing is on a GPU, each of those PDFs is copied out and placed at the front of the OCR queue. The walk keeps embedding pages and does not wait for that read to finish. The words are not written back into the ZIM. GPU OCR still reads one file at a time.
- Stop writes the stopped note after the run returns. A missing name had marked that stop as a failure after the file had already been stopped.
- A priority mark is removed when that file finishes embedding, and when the index is deleted.
- Log files stay for the life of the current knowledge index. Each day is its own file, and a new file starts at midnight. Deleting the collection, in Turbo or in Project NOMAD, clears those files. A log whose first line is older than the current collection is cleared when Turbo starts. **Export log** saves the kept files in one zip.
- Pull requests Turbo has taken up are listed in `docs/upstream-prs.md`, with what each one changed and how Turbo handled it.
- The host pane bar stops at the Settings page. That page is wider than the Index buttons, and dragging the bar further would slide the controls under the pane.

## 1.1.7

### Moderate

- A PDF or a picture still keeps its text layer, and the page image is still read. Words the text layer does not have are still added. The file is still not handed to NOMAD. Pages are read together. One Tesseract worker runs for each hardware thread after two threads are left free. A worker finishes the page it is on and waits while other programs are using the CPU, then takes a thread back. The process runs at a lower priority. A PDF page is drawn once, at 200 dpi, from the page box. A long side past 4000 pixels is scaled in that same draw.
- **Measure** samples a file that has not been started. A file that already has articles or chunks, is already partial, or already has a saved ETA keeps that ETA and is left alone. The pass can finish while those files are still unfinished. A file that is running with nothing stored is still a sample. **Then index** is unchanged.
- A ZIM walk drops each directory entry it has passed. A file whose HTML articles are followed by millions of other files, such as map tiles, no longer keeps those entries until memory runs out. Garbage collection alone does not free the native entries. The walk returns to the event loop so their destructors run. Every HTML article is still read, and a long page is still indexed in full. The extractor turns on garbage collection for that walk, and its launch command asks for it as well.

### Minor

- The library is walked once between files. That walk is the queue, the file list, and the download check. A file touched in the last 10 seconds stays out of the queue. While a file is open the folders are not walked again.

## 1.1.6

### Moderate

- Delete index still removes the collection. An upload is skipped only when that file itself has stored points. The count is exact. The keyword indexes on source, content type, and collection are created with PUT, including when the collection is already there. Without those indexes an approximate count was about half the points in the collection for every file, so uploads were marked done with no points stored.
- Hide finished and the file-list refresh keep painting. GTK 3's tree has no reorder call, and that missing call had stopped the list, the totals, and the buttons. The rows are ordered with move_before.

## 1.1.5

### Moderate

- **Then index** is the other half of **Measure**. It does nothing until a measurement is already going. It does not start indexing and it does not start a measurement. During a measurement it arms that same pass to keep indexing after the samples, including a pass that started while idle, without restarting the pass or clearing the samples already taken. The half shows that it took effect. **Measure** by itself still stops when it started from idle. During a run, **Measure** still samples and then keeps indexing.
- **Follow** keeps the newest log line in view when several lines arrive before the page has scrolled. Being behind only because new lines arrived is still following. Scrolling away holds that place until you return to the end or turn **Follow** on again. **Follow** off does not jump.
- The vertical bar that sets the host pane width reflows the Index controls, the Repair controls, and the log row so each control stays fully visible. The bar stops when the main area is as narrow as those controls can go, wrapped onto extra lines, and the list gives up that height. The file headings scroll with the folder list, so those columns do not push the buttons off. The window still asks for at most 480 by 280. If the window is already that small while the host pane is open, the host side shrinks.

### Minor

- The on/off and either/or controls are buttons rather than checkboxes. That covers **Host system graphs**, **Hide finished**, **Stay on**, **Auto**, **Errors**, **Info**, **Debug**, **Follow**, the export session choice, and Repair's **Quick repair** and **Complete repair**. The stay-on button is labeled **Stay on**. Its tip keeps the full sentence. Index groups **Start indexing**, **Stop**, **Rescan**, and **Stay on**, then the **Measure** / **Then index** control, then **Auto**, the chunk field, **Recommended**, and the server count. **Delete index** stays apart at the end.
- The folder-tree row of the file that is indexing carries a tree mark the other file rows do not. Status text is not that mark. The pinned row above the tree still names the file. The tree mark goes away when that file is no longer indexing. A closed folder does not gain a badge.
- Repair uses the same buttons. **Quick repair** and **Complete repair** are one choice, and Quick is still the default. **Scan**, **Start repair**, and **Stop** are grouped. **Optimize stuck segments** stays on its own row.

## 1.1.4

### Moderate

- The embed batch is a chunk count. Typing it changes the next embed call. **Recommended** sets the count to the safe call detected from the memory and CPU of the computer running Turbo. A saved percent opens as the chunk count that percent meant. **Auto** follows finished embed calls. It can go above the old top while a larger count is still faster. It steps down when a larger count is clearly slower, when the embed server fails the call, or when free card memory is low. A brief slow patch that later calls do not repeat does not move the count. Article length does not move the count, and a pace from another article length is not used. Another publication's pace is not a verdict.
- One embed server can open a second sequence when the card has room for another 2048-token context. Each sequence keeps that context. Long calls that get slower send it back to one sequence. The log says `embed sequences`.
- **Debug** starts off in the log pane. The session log file still records those lines.

### Minor

- The main window opens at the size and place it had when it last closed, and maximized if it was maximized. The log bar is placed again after the window has that size.
- The file list and the controls under it are one section. The bar above the log sizes that section by changing the list height. The controls stay against the top of the bar, and the log row stays against the bottom of it. **Host system graphs** is a checkbox. It opens a side pane, and a vertical bar sets that pane's width. Whether that pane is open, that width, and the log bar are remembered.
- The file list shows File type, then Size, and splits the pace into art/min and chk/s. Order chooses how unfinished files are indexed. The list is a folder tree for kb_uploads and zim. Folders start closed. A closed folder is not loaded into the list. Opening one loads its rows, and closing it drops them. The refresh updates the file being indexed and the library bar. An open folder stays open. The file being indexed stays in its own row above that tree. The library bar under the list is the full width of the list. Dragging a column edge moves that row and the tree together, and extra width stays on the last column. Hide finished takes indexed files out of the tree. Right-click a file for Index now or priority. Measure samples each unfinished file for about five minutes and fills in the ETAs. The window does not walk the whole library on every article, and saving file facts does not stop the window. While a file is indexing, the library folders are not walked again until that file finishes, and a progress save writes that file's facts without rewriting every other file. The chunk-count line and the card-memory line are gone. The number of embed servers running sits beside **Recommended**. **Export log** is on the log row, with **Log help** to its right. **Measure** is on the button row. **Then index**, beside **Measure**, samples the same way and then keeps indexing. **Measure** by itself still stops when it started while idle. Stopping a measure leaves **Measure** clickable once the run is idle. **Order** and **Hide finished** sit in the header beside **Host system graphs**, and the order is remembered. Each disk in that pane has a read graph and a write graph. A file that continues names the stored point count when its article paths are not listed again.
- The Qdrant status line no longer reads the container log. That read does not return, and a copy left behind keeps Docker busy after the window is closed.
- A PDF or picture stays on the file line while OCR reads it. Its row says OCR, and that row's progress is the page. The bar shows the page, and each page is written to the log as it finishes. That read does not use up the five-minute Measure sample. A file left before any of it was stored stays waiting.
- Right-click a file for Details. Size, location, dates, article and chunk counts, slowest and fastest speeds, the last measured ETA, and priority are saved with that file. Opening Turbo again shows them. A file that leaves the library is dropped from that record.
- The ZIM reader loads upcoming clusters while it reads the current page. It uses half of the cache libzim already chose and does not raise that cache. If the prefetch stops, the file continues.

## 1.1.3

### Moderate

- **Auto** remembers the pace of the size just below the current one, from finished embed calls. A long stay at one size no longer forgets that neighbor. It steps down when the current calls are clearly slower than that neighbor. A fast sample from earlier in the climb does not pull the slider down. A step that is not faster does not keep going. A small slowdown is still left alone. 150% remains only the top of the slider.

## 1.1.2

### Moderate

- **Auto** follows finished embed calls in both directions. It steps down when a larger call is clearly slower or the embed server struggles. A slowdown smaller than about a fifth is left alone. It tries one step higher again after about a minute and a half and more finished calls, and sooner when the pace of the work changes a lot. A probe that keeps up waits again before the next step. One odd slow call does not cut the batch. Card memory still stops a climb when little is free. 150% remains only the top of the slider.
- Routine optimization lines in the log are one sentence. An optimizer error keeps the full detail. **Errors**, **Info**, and **Debug** still only hide lines in the pane. Each window start keeps the previous session log and removes older ones. **Export log** can save the current session or that previous one. **Log help**, beside About, explains the lines Turbo writes on purpose.

## 1.1.1

### Moderate

- The line under the Index buttons recommends a batch size from finished embed calls. **Auto**, beside the slider, raises the call while those calls keep up and steps back when a larger call is slower or the embed server struggles. The stop is the fastest size measured. 150% remains only the top of the slider. The advice does not guess from the card.

## 1.1.0

### Major

- Indexing pauses before a new upsert when a plain segment is past the 4 GiB vector cap, or when free space is under twice the segment that would be copied. Points already stored stay. The pause is what stops that segment from growing past the size a later rewrite can copy.
- The embed-batch slider goes to 150%. 10% to 100% stay inside the budget detected on the computer running Turbo. Above 100% sends more chunks than the safe call. It does not change GPU clocks. 150% adds half of the safe call, rounded down to a whole number of chunks. A new install still starts at 55%. Moving the slider during a run changes the next embed call. The call already in flight is left alone. One embed server stays up.

### Moderate

- Repair has **Optimize stuck segments**. It asks Qdrant to rewrite an oversized or fully-deleted segment only when no optimization is already running, free space is at least twice that segment, and the in-memory graph fits in spare memory. Otherwise the click is refused and the collection is left unchanged. The reason is on the Repair status line and in the log.
- The Index page shows an optimization bar while indexing is paused for that rewrite. Each new pause starts the clock over. The Repair page shows whether an optimization is running, waiting for an update, refused, or in error. Qdrant does not report a percent for the in-memory build, so the bar moves without one.
- While indexing is running, a Qdrant problem is written to the log once. That covers an optimizer error, a red collection, a collection that stops answering, a failed status check, a failed point count, and a failed read of stored paths. When the collection is answering again, the log says so.

### Minor

- **Embed batch** sits on the button row, between **Export log** and **Delete index**, so the file bar and the library bar have the row above.
- Every Optimize click is written to the log: checking, refused, started, failed, or not started.
- The next major milestone is **Speed up segment optimization**. Segment builds are the bottleneck after the write hold. That work is not in this version.

## 1.0.3

### Minor

- Host opens a separate window for CPU, memory, GPU, and video memory. Each disk the library uses shows its size and its read and write speed, including a folder that lives on another disk. It stays off the Index page. The window remembers its size and place.
- The 110% end of the embed-batch slider is a label past the track, so it stays clear of the 100% mark.

## 1.0.2

### Moderate

- Index and Repair put the single-line controls on shared rows, so the file list gets at least half the page at the default window size when the log is open and the splits have not been dragged. Extra height still goes to the list. At 480 by 280 the list stays on screen and the control area stays mapped, so those controls can be scrolled into view.
- The header shows the package version. An About page, beside Index and Repair, names that version, Project NOMAD 1.35.1, and links to this repository and the Project NOMAD repository.

### Minor

- The corner link opens this repository. The README links to Project NOMAD.
- The README describes the CPU, GPU, memory, and disk spikes a run can show, and which of them mean the index is still working.

## 1.0.1

### Major

- A stored point now includes `active`. Stock NOMAD writes that flag, and opening the Knowledge Base page sets `active: true` on every point that does not have it. That rewrite holds the collection until it finishes, so Turbo stays on the current file and the article count does not move. Qdrant keeps writing the open segment, and the in-memory search graph grows with the index. New points carry the flag, so that page no longer has a missing field to rewrite. The flag is false only when that file's ingest row is turned off.

### Moderate

- While the collection does not answer, the Qdrant status says not to restart Qdrant or delete the index. It says a restart would replay the unfinished write. It also says whether the open segment is still gaining vectors, read from the segment file so the check does not take the collection lock.
- The indexing status line says Turbo is waiting on the current file, and not to restart Qdrant or delete the index.

### Minor

- The main window resizes from its edges again. List, control, and log minimums no longer add up to the whole screen.
- Shrinking the window keeps a file list on screen. Extra space goes to the list. The log and the controls keep the size set by their drag bar.
- Index and Repair each have a drag bar between the file list and the controls under it.
- The log drag bar sits under the Log row and sizes the log inside the window.
- The drag bars are a thin strip. The Qdrant status sits under the page switch, away from the log bar.
- Column edges still resize. Those positions are remembered.
- The main window links to the Project NOMAD repository.
- The README describes the Repair page, and how a ZIM resumes from the saved article instead of counting from the first article on every batch.
- The README names Project NOMAD 1.35.1 as the tested version, and describes the Index page, the log, the commands, and the Qdrant and embed-server errors.

## 1.0.0

### Major

- First published package of Nomad TURBO Index.
- One embed server. The slider sets the next call from 10% to 110% of the budget detected on the computer running Turbo.

### Moderate

- Index and Repair pages, and a tray icon while a run is active.

### Minor

- Delete index asks for the word DELETE before it removes the collection.

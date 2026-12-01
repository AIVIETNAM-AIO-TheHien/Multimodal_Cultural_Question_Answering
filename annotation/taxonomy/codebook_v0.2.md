# MMCultureQA English MENA annotation codebook v0.2

Status: **provisional**. One annotation unit is one image–question pair in Train or Dev. Use the canonical codes in [taxonomy_v0.2.json](taxonomy_v0.2.json). The research report §§4–6 defines the classification axes. The examples below are working interpretations of Train cases.

## Domain and subcategory

Identify the subject of the first requested answer component. Use the image to resolve its referent, then select the subject's narrowest supported category. The same image can receive different labels for different questions. For an explicit comparison, classify the shared subject or the first named subject if the comparison crosses domains.

| Domain | Include | Exclude |
|---|---|---|
| `food_beverage` | Edible products, drinks, their preparation and food service | Decorative workmanship on tableware belongs to arts and crafts. |
| `clothing` | Garments, headwear, jewelry and other worn adornment | A ceremony belongs to religion and rituals when the question targets the practice. |
| `architecture` | Buildings, structural details, streets and built infrastructure | Vehicle identity and use belong to everyday life. |
| `religion_rituals` | Ceremonies, ritual actions and sacred function or symbolism | Building form belongs to architecture. Secular performances belong to arts and crafts. |
| `arts_crafts` | Artwork, craft workmanship, decorated objects and performance | Dining function, worn use and sacred function take their respective domains. |
| `everyday_life` | Transport, commerce, secular public events, sports, work and landscapes | Use a more specific domain for questions about food, garments, architecture, ritual or artwork. |
| `other_or_unknown` | A clear subject outside the six domains, or a subject that cannot be resolved | If the domain is identifiable, use its own `unknown` subcategory when necessary. |

| Domain | Subcategory | Include and exclude |
|---|---|---|
| Food and beverage | `dish_beverage` | Finished food or drink identity, category or assortment. Use ingredients/preparation for a constituent or process. |
| Food and beverage | `ingredients_preparation` | Ingredients, cooking, assembly or preservation. Use dish/beverage for the identity of the finished item. |
| Food and beverage | `utensils_serving` | Tableware, serving equipment and use in serving or eating. Use crafts/materials for decorative workmanship. |
| Clothing | `garments_headwear` | Garment or head covering, its styling, wearing, or design. Use jewelry/accessories for a separate adornment. |
| Clothing | `jewelry_accessories` | Worn jewelry, watches, belts or other accessories. Use garments/headwear for clothing or head coverings. |
| Architecture | `building_landmark` | A whole structure or built landmark, including identity, location or history. Use features/materials for a specific element. |
| Architecture | `features_materials` | Building component, structural form, material or visible construction detail. Use building/landmark if the whole structure is the target. |
| Architecture | `urban_infrastructure` | Built streetscape, city layout, or the function of an infrastructure system. Use transport/commerce for an individual vehicle or service. |
| Religion and rituals | `ritual_festival` | Ceremony, liturgy, religious observance or ritual action. Use sacred objects/symbols if the question targets an item's ritual function. |
| Religion and rituals | `sacred_objects_symbols` | An object, sign, text or space understood through its sacred use or significance. Use arts and crafts for workmanship alone. |
| Arts and crafts | `fine_art_heritage` | Painting, relief, sculpture, or an artwork as a heritage artifact. Use crafts/materials when the question targets how a functional item was made or decorated. |
| Arts and crafts | `crafts_materials` | Handicraft, weaving, pottery, material or decoration as workmanship. Use the item's functional domain if the question asks about its use. |
| Arts and crafts | `performance` | Music, dance, instruments in performance, or performing arts. Use rituals for the ceremonial act itself and sports for competition. |
| Everyday life | `transport_commerce` | Vehicles, carriers, travel or market activities. Use urban/infrastructure for a system or streetscape and crafts/materials for crafts sold at a market. |
| Everyday life | `sports_public_events` | Sports, spectators, and secular public events. Use ritual/festival when the event's religious or ceremonial function is supported. |
| Everyday life | `daily_life_landscape` | Routine activities, work and natural landscapes. Use transport/commerce or sports/events when those are the focus. |
| Other or unknown | `out_of_scope` | The subject is clear and falls outside the six areas. Use `unknown` if the problem is ambiguity or missing evidence. |
| All domains | `unknown` | A known domain lacks enough information for its subcategory. Under `other_or_unknown`, the subject or domain itself is unresolved. Use a supported subcategory even when a separate claim is uncertain. |

Use `evidence_notes` to explain a substantive unknown decision. If a crowd by a mosque could be a secular rally or a religious ceremony and that distinction is decisive, keep the domain unresolved. A clear ceremony whose precise name is uncertain can still be a `ritual_festival`.

## Question intent and required skills

Set `compound` to true for independently answerable asks, including two asks of the same intent. The primary intent is the first requested component. Use the first later intent that differs from it as the secondary intent. Use null when there is no distinct later intent. A single explicit comparison is one ask.

| Intent | Include and exclude |
|---|---|
| `identification` | Ask for a name or category. Ask how it looks, how many, or what the writing says under Description. |
| `description` | Ask for a visible property, action, count, or transcription. Ask what the visible text means under Explanation. |
| `location` | Ask where a subject is or geographically originates. Ask why it originated there under Explanation. |
| `explanation` | Ask why, how, for what purpose, or with what meaning. Use Identification when a name is sufficient. |
| `comparison` | Ask explicitly to compare entities or times. Two independent descriptions form a compound question. |
| `other` | Use when an interpretable ask fits none of the five, or no intent can be resolved. Use a defined intent even if evidence for the answer is missing. |

Select each skill necessary to answer at least one required part. Record each label once. Leave the list empty only if a requirement cannot be inferred.

| Skill | Include and exclude |
|---|---|
| `visual_perception` | Inspect visible cues, count, locate, or read text. Exclude when the question text alone supplies the answer. |
| `entity_recognition` | Link cues to a specific named entity such as a carrier or landmark. Exclude generic object recognition and mere transcription. |
| `cultural_historical_geographical_knowledge` | Require factual context about traditions, periods, places or affiliations. Exclude directly readable or supplied facts when these suffice. |
| `reasoning` | Combine two or more premises to draw an inference. Record the premises briefly. Exclude simple looking, transcription or recalling one fact. |

## Evidence, country and image attributes

At Pass A record the cues you can observe and any anticipated need for corroboration. At Pass B record the evidence for each required claim. Evidence can have several labels. A genuinely supported part and a gap can coexist across different asks. Record the specific cue or gap in notes.

| Evidence | Include and exclude |
|---|---|
| `direct_visual` | Pixel-observable features, actions or positions. Use readable text for writing. |
| `readable_text` | Transcribable visible writing relevant to the question. Use insufficient/conflicting if relevant writing cannot be read. |
| `question_provided` | An explicit premise in the supplied question. A question asking for the country does not itself supply one. |
| `external_knowledge` | A relevant independently verified fact, or a specific fact that needs corroboration. State which in notes. The reference alone is insufficient corroboration. |
| `insufficient_or_conflicting` | A specific gap, ambiguity or clash in evidence. Name what is missing or conflicts. |

Country attribution refers to the relevant subject named in `attributed_to`, for example a product's documented origin, a landmark's location, or the country represented by a flag. Record an English country name and a concise basis. Prefer an explicit question premise, then readable text, then a diagnostic cue or specific known entity where its link is well grounded. If subjects refer to multiple countries, retain the first asked-for attribution and briefly note the others in evidence notes. Abstain on ambiguous motifs, shared regional cues or contradictory evidence. A carrier's affiliation has no bearing on where a particular photo was taken without further cues.

| Country source | Include and exclude |
|---|---|
| `question` | Country explicitly attributed to the focal subject in the question. Exclude a country simply listed as a possible answer. |
| `readable_text` | Image text explicitly links the subject to a country. Exclude ambiguous text such as an isolated street or company name. |
| `diagnostic_visual` | An unambiguous, visible national symbol or distinctive cue. Scope a flag to the country it represents. |
| `named_entity` | A confidently identified entity with a specific, known country relation. Document that relation. Exclude entities shared across borders or an uncertain identity. |
| `none` | No supported country attribution. Leave name, attributed_to and basis null. |

Set image type to `photo` for an ordinary photograph or single video frame, `archival_image` for recognizably historical imagery or scans, `document_or_graphic` for a map, illustration or document as the principal image, `composite` for multiple deliberately combined images, and `unknown` when format is unclear. Text overlays alone preserve the underlying format. Record visible, distinct focal subjects in `subject_count`, using null if undefined or uncountable. Use `small_or_unreadable_text` for relevant text too small to read confidently, `watermark` for a visible ownership or stock mark, and `low_quality` when blur, occlusion or compression materially impedes verification. A watermark can appear on an otherwise usable image.

## Reference claims and answerability

In Pass B identify the minimal claims required to satisfy all asks. Record one verifiable proposition per item. If the reference omits an essential part, state which claim is missing in that item's notes and mark the gap. Preserve plausible aliases and transliterations where the image or other evidence supports them. Place reference-only elaborations outside the asks in `extra_reference_details`. Explain material disagreements in `disagreement_notes`. For a missing or unusable reference, set `reference_uncertainty` to `missing_or_unusable`, use `unknown` for answer type and leave absent claims empty as needed. You can still judge question answerability from the remaining input.

| Answer type | Include and exclude |
|---|---|
| `name` | A name or category. Multiple requested items of the same form typically make a list. |
| `list` | An enumeration requested as a set. A name plus a substantive explanation is mixed. |
| `attribute` | A short nonnumeric property, activity, or transcription. Use explanation when why or how is required. |
| `number` | A count, date or quantity primarily expressed as a number. |
| `explanation` | A substantive causal, functional, historical or symbolic account. |
| `mixed` | Two or more distinct required answer forms. Incidental reference details do not change the type. |
| `other` | A recognizable form outside the listed types, such as a standalone yes/no. |
| `unknown` | Missing, unusable or unclassifiable answer form. |

| Claim support | Include and exclude |
|---|---|
| `grounded` | Image or question supports the claim. Name the cue. The reference alone is insufficient. |
| `external_needed` | An identifiable factual claim needs an independent source beyond image/question. Note the relevant fact and any verification. |
| `unsupported` | Essential evidence is missing, a statement is speculative, or the referent cannot be corroborated. Use conflicting for a demonstrable contradiction. |
| `conflicting` | Credible available evidence directly contradicts the claim. Describe the conflict. |

Use `answerable` when all essential asks are grounded in the image/question, `partially_answerable` when some are grounded, `requires_external_knowledge` when all essential asks remain ungrounded and can be resolved by identifiable external facts, `unanswerable` when no essential ask has sufficient or identifiable support, and `unknown` when the available inputs prevent even that judgment. A reference may be unreliable while the question is answerable from the original inputs.

Set `reference_uncertainty` to the first applicable value in this order: `missing_or_unusable` for an absent or uninterpretable reference, `conflicting` for a demonstrable contradiction, `unsupported_detail` for an essential claim that remains uncorroborated or is omitted, `hedged_or_ambiguous` for qualified wording or multiple plausible readings, and `none_observed` when review finds none of those issues.

## Train examples

These are working examples reviewed against the original Train image and question. They illustrate label decisions and evidence boundaries. Keep these IDs out of a future independent audit.

| Train sample ID | Annotation decision |
|---|---|
| `413e86ff411e437ff5f9b8df434b436d70c9b1703e00e017d1761c70d5d669a2` | Teapot and cup patterns. Use `arts_crafts / crafts_materials` with Description. The floral decoration is directly visible. |
| `3e80be097b60c92b473814f9ad53db6e63bf3229543924b45eb7329a42cdffc9` | Tray items and how they work together for serving. Use `food_beverage / utensils_serving`. Describe visible items and mark any claimed conventional use separately. |
| `56714b1b9833d8450001d0c2874038ed37a392aa7dc770c343bce415e399405f` | Spread ingredients and preservation. Use `food_beverage / ingredients_preparation`. The label names sundried tomatoes and extra virgin olive oil, and says the product was made in Tunisia. It provides no full preservation process. |
| `578575f4ee54dc44df0da2b3a5d969c3a651e08df7599f066bcea023e5b6d144` | Food assortment in a box. Use `food_beverage / dish_beverage`. Distinguish recognizable foods from guesses about packaged contents. |
| `74fee6dc9c37690df4d64af17fee3fb0759865452dd0d26a96878810d348be52` | Traditional clothing on the person. Use `clothing / garments_headwear`. The question supplies Saudi garment context without proving the wearer's nationality. |
| `a4e545ae0be85bc55319db5bf0dcfcc6dfaee601592061751cb371954331daa0` | Necklace material and pendant shape. Use `clothing / jewelry_accessories`. Both asks can share Description. Appearance alone cannot verify metal composition. |
| `179c8abc236d25a6d21d705b53d0221e0efcc0fab923cd4793f81071ad02cb2e` | Identity of a landmark behind a beach. Use `architecture / building_landmark`, following the asked-about landmark. |
| `0d4a39f6ccd99d24226281eb516d268db888a7954f0aef474aa4db4ebdf0e2c6` | Prominent mosque features. Use `architecture / features_materials`. The minarets are visible physical features. |
| `ed986193af49bf0c8304d206cbdd26eab1224c3129caab1f791810fec90acfc0` | Features of a downtown Amman street. Use `architecture / urban_infrastructure`. The question and overlay both name the location. |
| `43c45ae79fd6e95f807c58d90135765543855ddd261fc24c2724a35f6572faf6` | Visible elements of a ceremony. Use `religion_rituals / ritual_festival`. Give observable details without claiming the participants' nationality. |
| `d35fb156d2d832c7c4b727f105e38e09cd4eef2f8d69aec9812490696fe83728` | Function of a Quran stand first, artistic features second. Use `religion_rituals / sacred_objects_symbols`, Explanation then Description. |
| `bd03043b770411c53bd953fddf44dfe788fc85e00551c1d3b1941575d776cfb2` | History of a lion relief. Use `arts_crafts / fine_art_heritage`. The image shows the relief. Dating or historical significance needs corroboration. |
| `9f2da08b0016952f5947a335d1809a1ec188a85c70d68270089818f2aa41c03a` | Instrument played by the person. Use `arts_crafts / performance`. The visible instrument supports identification at the level its details justify. |
| `46fcc385b21317340009ae2216bc250c5ac1b37618661b5548759d474b6f4f0c` | Carrier identity then design significance. Use `everyday_life / transport_commerce`, Identification then Explanation. The livery can identify the airline. Flag symbolism and the runway location are separate claims. |
| `140094ce7d5e1555413956b98fc3b36b8f57a2a275e8fdadbdc5850a16e95fb3` | Broad activity question with clear football cues. Use `everyday_life / sports_public_events`. The exact match does not have to be identified to choose the subcategory. |
| `976c297867779c4cc45ce1a17bedf04bab8c456cccaeefdc308e4ca9f3fadb82` | Healthcare worker's activity. Use `everyday_life / daily_life_landscape`. Clothing is contextual. |
| `9b8fde18f702baabcef6b8bc692b6eb5e151bd40a3a3a88e47c75ded68ad0080` | Standalone national flag and its symbolism. A secular flag as the subject can be `other_or_unknown / out_of_scope`. The street provides context and the flag's exact identification still requires clear cues. |
| `a9a3fafa4138b4d7ac80e92cc9066c916623574ad92e37f7cdff1d990112cd6b` | Crowd near a mosque. If the visible cues cannot distinguish the asked-about event from both a public gathering and a religious observance, use `other_or_unknown / unknown`, with the ambiguity in notes. |

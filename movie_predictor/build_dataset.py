"""Build 400+ movie dataset - Part 1: Bollywood + South Indian"""
import pandas as pd
import numpy as np
import json, os
from datetime import datetime

# Format: (title,year,lang,genres,country,director,actors,budget,collection,plot,rating)
MOVIES = [
("Lagaan",2001,"Hindi","Drama|Sports","India","Ashutosh Gowariker","Aamir Khan;Gracy Singh","25 Cr","65 Cr","Village rebels against unfair British tax through cricket",8.1),
("3 Idiots",2009,"Hindi","Comedy|Drama","India","Rajkumar Hirani","Aamir Khan;Madhavan;Sharman Joshi","55 Cr","202 Cr","Three engineering students challenge a rigid education system",8.4),
("Dilwale Dulhania Le Jayenge",1995,"Hindi","Romance|Drama","India","Aditya Chopra","Shah Rukh Khan;Kajol","4 Cr","100 Cr","Two NRIs fall in love during a Europe trip",8.1),
("Sholay",1975,"Hindi","Action|Adventure","India","Ramesh Sippy","Amitabh Bachchan;Dharmendra","2 Cr","35 Cr","Two criminals hired to capture a ruthless dacoit",8.2),
("Dangal",2016,"Hindi","Sports|Biography","India","Nitesh Tiwari","Aamir Khan;Fatima Sana Shaikh","70 Cr","387 Cr","Father trains daughters to become wrestling champions",8.3),
("PK",2014,"Hindi","Comedy|Drama","India","Rajkumar Hirani","Aamir Khan;Anushka Sharma","85 Cr","340 Cr","An alien questions religious practices on Earth",8.1),
("Bajrangi Bhaijaan",2015,"Hindi","Drama|Comedy","India","Kabir Khan","Salman Khan;Kareena Kapoor","90 Cr","320 Cr","Man reunites a mute Pakistani girl with her family",8.0),
("Andhadhun",2018,"Hindi","Thriller|Crime","India","Sriram Raghavan","Ayushmann Khurrana;Tabu","32 Cr","75 Cr","Blind pianist witnesses a murder in a twisted tale",8.3),
("Taare Zameen Par",2007,"Hindi","Drama|Family","India","Aamir Khan","Aamir Khan;Darsheel Safary","12 Cr","80 Cr","Teacher helps a dyslexic child discover his talent",8.4),
("Chak De India",2007,"Hindi","Sports|Drama","India","Shimit Amin","Shah Rukh Khan","30 Cr","70 Cr","Disgraced hockey coach leads women team to World Cup",8.2),
("Kabhi Khushi Kabhie Gham",2001,"Hindi","Drama|Family","India","Karan Johar","Shah Rukh Khan;Amitabh Bachchan;Kajol","39 Cr","136 Cr","Family torn apart by class differences reunites",7.4),
("Rang De Basanti",2006,"Hindi","Drama|Action","India","Rakeysh Omprakash Mehra","Aamir Khan;Siddharth","30 Cr","98 Cr","College students inspired by freedom fighters take action",8.1),
("Dil Chahta Hai",2001,"Hindi","Comedy|Romance","India","Farhan Akhtar","Aamir Khan;Saif Ali Khan;Akshaye Khanna","25 Cr","46 Cr","Three friends navigate love and life after college",8.1),
("Gangs of Wasseypur",2012,"Hindi","Crime|Action","India","Anurag Kashyap","Manoj Bajpayee;Nawazuddin Siddiqui","7 Cr","51 Cr","Multi-generational crime saga in a coal-mining town",8.2),
("Barfi",2012,"Hindi","Romance|Comedy","India","Anurag Basu","Ranbir Kapoor;Priyanka Chopra","32 Cr","120 Cr","Deaf-mute man wins hearts with his charm",8.1),
("Queen",2014,"Hindi","Comedy|Drama","India","Vikas Bahl","Kangana Ranaut","26 Cr","97 Cr","Jilted bride goes on her honeymoon alone",8.2),
("Gully Boy",2019,"Hindi","Drama|Music","India","Zoya Akhtar","Ranveer Singh;Alia Bhatt","72 Cr","240 Cr","Mumbai slum rapper rises to fame through hip-hop",7.9),
("Drishyam",2015,"Hindi","Thriller|Crime","India","Nishikant Kamat","Ajay Devgn;Tabu","44 Cr","76 Cr","Man protects family by fabricating evidence after accidental killing",8.2),
("Kahaani",2012,"Hindi","Thriller|Mystery","India","Sujoy Ghosh","Vidya Balan","8 Cr","76 Cr","Pregnant woman searches for missing husband in Kolkata",8.1),
("Piku",2015,"Hindi","Comedy|Drama","India","Shoojit Sircar","Deepika Padukone;Amitabh Bachchan;Irrfan Khan","38 Cr","83 Cr","Father-daughter road trip from Delhi to Kolkata",7.6),
("Raazi",2018,"Hindi","Thriller|Drama","India","Meghna Gulzar","Alia Bhatt;Vicky Kaushal","35 Cr","123 Cr","Indian spy marries into a Pakistani military family",7.8),
("Article 15",2019,"Hindi","Crime|Drama","India","Anubhav Sinha","Ayushmann Khurrana","30 Cr","65 Cr","IPS officer investigates caste-based crimes in rural India",8.1),
("Stree",2018,"Hindi","Horror|Comedy","India","Amar Kaushik","Rajkummar Rao;Shraddha Kapoor","25 Cr","130 Cr","Town terrorized by a woman ghost who abducts men",7.5),
("Udta Punjab",2016,"Hindi","Crime|Drama","India","Abhishek Chaubey","Shahid Kapoor;Alia Bhatt;Kareena Kapoor","42 Cr","60 Cr","Drug epidemic grips Punjab across different lives",7.7),
("Pink",2016,"Hindi","Drama|Thriller","India","Aniruddha Roy Chowdhury","Amitabh Bachchan;Taapsee Pannu","22 Cr","21 Cr","Lawyer defends three women accused of assault",8.1),
("Badhaai Ho",2018,"Hindi","Comedy|Drama","India","Amit Sharma","Ayushmann Khurrana;Neena Gupta","29 Cr","137 Cr","Family chaos when middle-aged parents announce pregnancy",7.9),
("Bhaag Milkha Bhaag",2013,"Hindi","Biography|Sports","India","Rakeysh Omprakash Mehra","Farhan Akhtar","35 Cr","100 Cr","Biopic of legendary Indian sprinter Milkha Singh",8.2),
("Swades",2004,"Hindi","Drama","India","Ashutosh Gowariker","Shah Rukh Khan","22 Cr","24 Cr","NRI returns to transform his childhood village",8.2),
("Munna Bhai M.B.B.S.",2003,"Hindi","Comedy|Drama","India","Rajkumar Hirani","Sanjay Dutt;Arshad Warsi","7 Cr","42 Cr","Gangster poses as medical student to please his father",8.1),
("Lage Raho Munna Bhai",2006,"Hindi","Comedy|Drama","India","Rajkumar Hirani","Sanjay Dutt;Vidya Balan","28 Cr","130 Cr","Gangster uses Gandhigiri to solve problems",8.1),
("Zindagi Na Milegi Dobara",2011,"Hindi","Comedy|Drama","India","Zoya Akhtar","Hrithik Roshan;Farhan Akhtar;Abhay Deol","41 Cr","90 Cr","Three friends on a bachelor trip across Spain",8.2),
("Yeh Jawaani Hai Deewani",2013,"Hindi","Romance|Comedy","India","Ayan Mukerji","Ranbir Kapoor;Deepika Padukone","45 Cr","190 Cr","Free-spirited man reconnects with his college crush",7.2),
("Hera Pheri",2000,"Hindi","Comedy|Crime","India","Priyadarshan","Akshay Kumar;Sunil Shetty;Paresh Rawal","7 Cr","25 Cr","Three tenants stumble into a kidnapping ransom scheme",8.2),
("Chhichhore",2019,"Hindi","Comedy|Drama","India","Nitesh Tiwari","Sushant Singh Rajput;Shraddha Kapoor","56 Cr","215 Cr","Father shares college memories to inspire injured son",8.2),
("Haider",2014,"Hindi","Drama|Thriller","India","Vishal Bhardwaj","Shahid Kapoor;Tabu","28 Cr","56 Cr","Hamlet adaptation set in conflict-torn Kashmir",8.1),
("Padmaavat",2018,"Hindi","Drama|History","India","Sanjay Leela Bhansali","Deepika Padukone;Ranveer Singh","190 Cr","300 Cr","Rajput queen chooses death over surrender to invader",7.0),
("Kai Po Che",2013,"Hindi","Drama","India","Abhishek Kapoor","Sushant Singh Rajput;Rajkummar Rao","25 Cr","33 Cr","Three friends affected by earthquake and communal riots",7.8),
("Super 30",2019,"Hindi","Biography|Drama","India","Vikas Bahl","Hrithik Roshan","50 Cr","208 Cr","Math teacher coaches underprivileged students for IIT entrance",7.8),
("Pathaan",2023,"Hindi","Action|Thriller","India","Siddharth Anand","Shah Rukh Khan;Deepika Padukone;John Abraham","250 Cr","1050 Cr","RAW agent thwarts bio-weapon terror attack on India",6.5),
("Jawan",2023,"Hindi","Action|Thriller","India","Atlee","Shah Rukh Khan;Nayanthara","300 Cr","1100 Cr","Vigilante jailer fights corruption for justice",7.1),
("Animal",2023,"Hindi","Action|Crime","India","Sandeep Reddy Vanga","Ranbir Kapoor;Anil Kapoor","165 Cr","900 Cr","Son's violent obsession to protect his industrialist father",6.2),
("12th Fail",2023,"Hindi","Biography|Drama","India","Vidhu Vinod Chopra","Vikrant Massey","20 Cr","60 Cr","Village boy overcomes failures to crack UPSC exam",9.2),
("Gadar: Ek Prem Katha",2001,"Hindi","Action|Romance","India","Anil Sharma","Sunny Deol;Ameesha Patel","15 Cr","65 Cr","Man crosses border into Pakistan to rescue his wife",7.5),
("Rockstar",2011,"Hindi","Drama|Music","India","Imtiaz Ali","Ranbir Kapoor;Nargis Fakhri","36 Cr","69 Cr","Aspiring musician finds fame through heartbreak",7.7),
("Tamasha",2015,"Hindi","Romance|Drama","India","Imtiaz Ali","Ranbir Kapoor;Deepika Padukone","60 Cr","68 Cr","Man torn between corporate life and storytelling passion",7.4),
("Highway",2014,"Hindi","Drama|Romance","India","Imtiaz Ali","Alia Bhatt;Randeep Hooda","18 Cr","17 Cr","Kidnapped girl finds freedom with her captor on a journey",7.6),
("Kapoor and Sons",2016,"Hindi","Drama|Family","India","Shakun Batra","Sidharth Malhotra;Alia Bhatt;Fawad Khan","28 Cr","72 Cr","Dysfunctional family reunites for ailing grandfather",7.7),
("Wake Up Sid",2009,"Hindi","Comedy|Romance","India","Ayan Mukerji","Ranbir Kapoor;Konkona Sen","20 Cr","28 Cr","Lazy rich boy learns responsibility after befriending a writer",7.5),
("2 States",2014,"Hindi","Romance|Comedy","India","Abhishek Varman","Arjun Kapoor;Alia Bhatt","36 Cr","104 Cr","Couple navigates cross-cultural family drama to marry",7.1),
("Kesari",2019,"Hindi","Action|War","India","Anurag Singh","Akshay Kumar","150 Cr","207 Cr","21 Sikh soldiers fight 10000 Afghan invaders at Saragarhi",7.5),
("Mission Mangal",2019,"Hindi","Drama|Biography","India","Jagan Shakti","Akshay Kumar;Vidya Balan","28 Cr","290 Cr","ISRO scientists launch India Mars mission on a shoestring budget",6.5),
("Bhool Bhulaiyaa",2007,"Hindi","Comedy|Horror","India","Priyadarshan","Akshay Kumar;Vidya Balan","20 Cr","46 Cr","Psychiatrist investigates haunting in a royal mansion",7.4),
("Dabangg",2010,"Hindi","Action|Comedy","India","Abhinav Kashyap","Salman Khan;Sonakshi Sinha","42 Cr","214 Cr","Fearless corrupt cop takes on local gangster",5.7),
("Ek Tha Tiger",2012,"Hindi","Action|Thriller","India","Kabir Khan","Salman Khan;Katrina Kaif","75 Cr","198 Cr","Indian spy falls in love with a Pakistani spy",5.2),
("Dhoom",2004,"Hindi","Action|Thriller","India","Sanjay Gadhvi","Abhishek Bachchan;John Abraham;Uday Chopra","18 Cr","31 Cr","Cops chase a gang of bike-riding thieves across India",6.5),
("War",2019,"Hindi","Action|Thriller","India","Siddharth Anand","Hrithik Roshan;Tiger Shroff","150 Cr","475 Cr","Indian agent hunts his rogue mentor across the globe",6.2),
("Singham",2011,"Hindi","Action|Drama","India","Rohit Shetty","Ajay Devgn;Kajal Aggarwal","40 Cr","100 Cr","Honest cop takes on a powerful politician and gangster",6.9),
("Don",2006,"Hindi","Action|Crime","India","Farhan Akhtar","Shah Rukh Khan;Priyanka Chopra","40 Cr","59 Cr","Lookalike replaces a drug lord to bring down his empire",7.2),
("Golmaal",2006,"Hindi","Comedy","India","Rohit Shetty","Ajay Devgn;Arshad Warsi;Sharman Joshi","12 Cr","33 Cr","Four misfits trick a blind couple and face consequences",7.0),
("Pushpa The Rise",2021,"Hindi","Action|Drama","India","Sukumar","Allu Arjun;Rashmika Mandanna","200 Cr","365 Cr","Red sandalwood smuggler rises against corrupt officials",7.6),
("Black",2005,"Hindi","Drama","India","Sanjay Leela Bhansali","Amitabh Bachchan;Rani Mukerji","15 Cr","20 Cr","Teacher transforms a deaf-blind girl through determination",8.2),
("Guru",2007,"Hindi","Biography|Drama","India","Mani Ratnam","Abhishek Bachchan;Aishwarya Rai","32 Cr","48 Cr","Village boy becomes India biggest business tycoon",7.6),
("Taal",1999,"Hindi","Romance|Drama","India","Subhash Ghai","Aishwarya Rai;Akshaye Khanna","25 Cr","36 Cr","Musical love story between a singer and a rich boy",7.0),
("Hum Dil De Chuke Sanam",1999,"Hindi","Romance|Drama","India","Sanjay Leela Bhansali","Salman Khan;Aishwarya Rai;Ajay Devgn","25 Cr","44 Cr","Husband helps wife reunite with the man she truly loves",7.2),
("Ghajini",2008,"Hindi","Action|Thriller","India","A.R. Murugadoss","Aamir Khan;Asin","80 Cr","114 Cr","Amnesiac man hunts his girlfriends killer using notes and tattoos",7.1),
("Veer Zaara",2004,"Hindi","Romance|Drama","India","Yash Chopra","Shah Rukh Khan;Preity Zinta","25 Cr","42 Cr","Indian pilot and Pakistani woman separated by politics reunite",7.8),
("Kuch Kuch Hota Hai",1998,"Hindi","Romance|Comedy","India","Karan Johar","Shah Rukh Khan;Kajol;Rani Mukerji","15 Cr","48 Cr","Widower reconnects with college best friend years later",7.5),
("Dhoom 3",2013,"Hindi","Action|Thriller","India","Vijay Krishna Acharya","Aamir Khan;Abhishek Bachchan;Katrina Kaif","125 Cr","285 Cr","Chicago circus performer plots revenge against a bank",5.5),
("Wazir",2016,"Hindi","Thriller|Drama","India","Bejoy Nambiar","Amitabh Bachchan;Farhan Akhtar","36 Cr","60 Cr","Grieving cop and wheelchair-bound chess master unite for justice",7.1),
("Thappad",2020,"Hindi","Drama","India","Anubhav Sinha","Taapsee Pannu","24 Cr","30 Cr","Woman leaves husband after a public slap",7.6),
("Mulk",2018,"Hindi","Drama|Thriller","India","Anubhav Sinha","Rishi Kapoor;Taapsee Pannu","25 Cr","30 Cr","Muslim family fights terrorism accusation in court",7.9),
("Airlift",2016,"Hindi","Drama|Thriller","India","Raja Krishna Menon","Akshay Kumar","32 Cr","128 Cr","Businessman evacuates Indians from Kuwait during Iraq invasion",7.9),
("Toilet Ek Prem Katha",2017,"Hindi","Comedy|Drama","India","Shree Narayan Singh","Akshay Kumar;Bhumi Pednekar","24 Cr","134 Cr","Bride demands a toilet causes a social revolution",6.9),
("Badla",2019,"Hindi","Thriller|Mystery","India","Sujoy Ghosh","Amitabh Bachchan;Taapsee Pannu","20 Cr","88 Cr","Businesswoman hires lawyer to defend herself in murder case",7.8),
("Singh Is Kinng",2008,"Hindi","Comedy|Action","India","Anees Bazmee","Akshay Kumar;Katrina Kaif","65 Cr","98 Cr","Village simpleton accidentally becomes underworld kingpin",5.3),
("Bhool Bhulaiyaa 2",2022,"Hindi","Comedy|Horror","India","Anees Bazmee","Kartik Aaryan;Kiara Advani","70 Cr","266 Cr","Man pretends to be ghostbuster in a haunted mansion",5.7),
("Drishyam 2",2022,"Hindi","Thriller|Crime","India","Abhishek Pathak","Ajay Devgn;Tabu","50 Cr","240 Cr","Family man faces new threats as buried secrets resurface",7.4),
("Jai Bhim",2021,"Hindi","Drama|Legal","India","T.J. Gnanavel","Suriya","15 Cr","45 Cr","Lawyer fights for a tribal mans wrongful imprisonment",8.8),
("Shershaah",2021,"Hindi","Biography|War","India","Vishnuvardhan","Sidharth Malhotra;Kiara Advani","50 Cr","OTT","Biopic of Kargil war hero Captain Vikram Batra",8.4),
("The Kashmir Files",2022,"Hindi","Drama|History","India","Vivek Agnihotri","Anupam Kher;Mithun Chakraborty","15 Cr","340 Cr","Exodus of Kashmiri Pandits from the valley in 1990",8.3),
("Gangubai Kathiawadi",2022,"Hindi","Biography|Crime","India","Sanjay Leela Bhansali","Alia Bhatt","100 Cr","210 Cr","Young woman becomes powerful madam of Mumbai red-light district",7.5),
("Rocky Aur Rani Kii Prem Kahaani",2023,"Hindi","Romance|Comedy","India","Karan Johar","Ranveer Singh;Alia Bhatt","170 Cr","350 Cr","Couple from contrasting families navigates cultural clash",6.3),
("Fighter",2024,"Hindi","Action|Drama","India","Siddharth Anand","Hrithik Roshan;Deepika Padukone","250 Cr","350 Cr","IAF pilots defend India from aerial terror attacks",5.8),
("Stree 2",2024,"Hindi","Horror|Comedy","India","Amar Kaushik","Rajkummar Rao;Shraddha Kapoor","60 Cr","850 Cr","Town faces new supernatural threat from a headless entity",7.3),
("OMG 2",2023,"Hindi","Comedy|Drama","India","Amit Rai","Akshay Kumar;Pankaj Tripathi","40 Cr","210 Cr","Father fights for sex education in school curriculum",8.0),
("Sam Bahadur",2023,"Hindi","Biography|War","India","Meghna Gulzar","Vicky Kaushal","70 Cr","85 Cr","Biopic of legendary Indian Field Marshal Sam Manekshaw",7.4),
# South Indian - Tamil
("Baahubali The Beginning",2015,"Tamil","Action|Fantasy","India","S.S. Rajamouli","Prabhas;Rana Daggubati","180 Cr","650 Cr","Young man discovers royal origins and fights for throne",8.0),
("Baahubali 2 The Conclusion",2017,"Tamil","Action|Fantasy","India","S.S. Rajamouli","Prabhas;Rana Daggubati","250 Cr","1810 Cr","Warrior king battles treacherous cousin for rightful throne",8.2),
("Vikram",2022,"Tamil","Action|Thriller","India","Lokesh Kanagaraj","Kamal Haasan;Vijay Sethupathi;Fahadh Faasil","150 Cr","410 Cr","Retired agent hunts masked vigilantes linked to drug syndicate",8.4),
("Master",2021,"Tamil","Action|Thriller","India","Lokesh Kanagaraj","Vijay;Vijay Sethupathi","100 Cr","240 Cr","College professor takes on gangster running juvenile crime ring",6.8),
("Ponniyin Selvan Part 1",2022,"Tamil","Drama|History","India","Mani Ratnam","Vikram;Aishwarya Rai","500 Cr","500 Cr","Chola prince navigates political conspiracy for the throne",7.5),
("Kaithi",2019,"Tamil","Action|Thriller","India","Lokesh Kanagaraj","Karthi","25 Cr","102 Cr","Ex-convict helps cops fight drug lords in one night",8.5),
("Ratsasan",2018,"Tamil","Thriller|Crime","India","Ram Kumar","Vishnu Vishal","8 Cr","27 Cr","Aspiring filmmaker turned cop hunts a serial killer",8.5),
("Super Deluxe",2019,"Tamil","Drama|Comedy","India","Thiagarajan Kumararaja","Vijay Sethupathi;Fahadh Faasil","20 Cr","25 Cr","Four interconnected stories unfold in one chaotic day",8.4),
("96",2018,"Tamil","Romance|Drama","India","C. Prem Kumar","Vijay Sethupathi;Trisha","4 Cr","60 Cr","High school sweethearts reunite after 22 years apart",8.5),
("Asuran",2019,"Tamil","Drama|Action","India","Vetrimaaran","Dhanush","16 Cr","100 Cr","Father protects son from caste-based violence in village",8.4),
("Soorarai Pottru",2020,"Tamil","Biography|Drama","India","Sudha Kongara","Suriya","70 Cr","OTT","Man fights to launch affordable airline for common people",8.7),
("Karnan",2021,"Tamil","Drama|Action","India","Mari Selvaraj","Dhanush","25 Cr","75 Cr","Village youth leads revolt for a bus stop against oppression",8.2),
("Jailer",2023,"Tamil","Action|Comedy","India","Nelson","Rajinikanth;Mohanlal","200 Cr","600 Cr","Retired jailer goes after drug cartel to avenge his son",6.9),
("Leo",2023,"Tamil","Action|Thriller","India","Lokesh Kanagaraj","Vijay","200 Cr","550 Cr","Cafe owner with violent past drawn back into underworld",5.8),
("Mersal",2017,"Tamil","Action|Drama","India","Atlee","Vijay","120 Cr","260 Cr","Doctor duo fights against corporate medical corruption",7.8),
("Thani Oruvan",2015,"Tamil","Thriller|Action","India","Mohan Raja","Jayam Ravi;Arvind Swamy","22 Cr","55 Cr","Honest cop battles a brilliant pharmaceutical villain",8.3),
("Kabali",2016,"Tamil","Action|Drama","India","Pa. Ranjith","Rajinikanth","120 Cr","205 Cr","Gangster returns from prison seeking his lost family",5.8),
# South Indian - Telugu
("RRR",2022,"Telugu","Action|Drama","India","S.S. Rajamouli","Ram Charan;NTR Jr.","550 Cr","1200 Cr","Two freedom fighters unite against British colonial rule",8.0),
("Eega",2012,"Telugu","Fantasy|Thriller","India","S.S. Rajamouli","Nani;Samantha","30 Cr","130 Cr","Murdered man reincarnates as a housefly to take revenge",8.1),
("Magadheera",2009,"Telugu","Action|Fantasy","India","S.S. Rajamouli","Ram Charan;Kajal Aggarwal","35 Cr","150 Cr","Warrior reincarnates to save his love across centuries",7.8),
("Ala Vaikunthapurramuloo",2020,"Telugu","Action|Comedy","India","Trivikram","Allu Arjun;Pooja Hegde","100 Cr","265 Cr","Man switched at birth discovers his true wealthy family",7.3),
("Rangasthalam",2018,"Telugu","Drama|Action","India","Sukumar","Ram Charan;Samantha","60 Cr","216 Cr","Hearing-impaired man fights oppressive village president",8.2),
("Jersey",2019,"Telugu","Sports|Drama","India","Gowtam Tinnanuri","Nani;Shraddha Srinath","15 Cr","65 Cr","Failed cricketer attempts comeback at 36 for his son",8.6),
("Mahanati",2018,"Telugu","Biography|Drama","India","Nag Ashwin","Keerthy Suresh","20 Cr","80 Cr","Tragic life story of legendary actress Savitri",8.5),
("Pokiri",2006,"Telugu","Action|Thriller","India","Puri Jagannadh","Mahesh Babu","18 Cr","64 Cr","Undercover cop infiltrates crime syndicate",8.0),
("Arjun Reddy",2017,"Telugu","Romance|Drama","India","Sandeep Reddy Vanga","Vijay Deverakonda","5 Cr","51 Cr","Brilliant surgeon self-destructs after devastating breakup",8.1),
("Pushpa 2 The Rule",2024,"Telugu","Action|Drama","India","Sukumar","Allu Arjun;Rashmika Mandanna","400 Cr","1800 Cr","Smuggler king expands empire against ruthless cop",6.3),
("Salaar",2023,"Telugu","Action|Thriller","India","Prashanth Neel","Prabhas","270 Cr","600 Cr","Man drawn into violent tribal power struggle",6.0),
("Dookudu",2011,"Telugu","Action|Comedy","India","Srinu Vaitla","Mahesh Babu","30 Cr","75 Cr","NRI cop creates fake world to please his comatose father",7.3),
# South Indian - Malayalam
("Drishyam",2013,"Malayalam","Thriller|Drama","India","Jeethu Joseph","Mohanlal","4 Cr","75 Cr","Cable TV operator covers up a murder to protect his family",8.6),
("Premam",2015,"Malayalam","Romance|Comedy","India","Alphonse Puthren","Nivin Pauly","4 Cr","43 Cr","Three love stories across different phases of a mans life",8.3),
("Bangalore Days",2014,"Malayalam","Drama|Comedy","India","Anjali Menon","Dulquer Salmaan;Nazriya Nazim;Nivin Pauly","6 Cr","51 Cr","Three cousins chase dreams in Bangalore",8.3),
("Kumbalangi Nights",2019,"Malayalam","Drama|Comedy","India","Madhu C. Narayanan","Shane Nigam;Fahadh Faasil","4 Cr","31 Cr","Four brothers navigate love and family in a fishing village",8.5),
("Charlie",2015,"Malayalam","Adventure|Romance","India","Martin Prakkat","Dulquer Salmaan;Parvathy","7 Cr","30 Cr","Woman follows trail of a mysterious free-spirited traveler",7.9),
("Lucifer",2019,"Malayalam","Action|Political","India","Prithviraj Sukumaran","Mohanlal;Prithviraj;Vivek Oberoi","53 Cr","204 Cr","Enigmatic leader enters politics after mentors death",7.3),
("Maheshinte Prathikaaram",2016,"Malayalam","Comedy|Drama","India","Dileesh Pothan","Fahadh Faasil","3 Cr","23 Cr","Village photographer vows not to wear slippers until revenge",8.2),
("Jallikattu",2019,"Malayalam","Thriller|Drama","India","Lijo Jose Pellissery","Antony Varghese","5 Cr","10 Cr","Escaped buffalo triggers chaos exposing villagers primal nature",7.7),
("Virus",2019,"Malayalam","Drama|Thriller","India","Aashiq Abu","Parvathy;Revathi;Tovino Thomas","8 Cr","15 Cr","Medical team battles deadly Nipah virus outbreak in Kerala",8.1),
# South Indian - Kannada
("KGF Chapter 1",2018,"Kannada","Action|Drama","India","Prashanth Neel","Yash","80 Cr","250 Cr","Orphan rises to power in violent gold mining region",8.2),
("KGF Chapter 2",2022,"Kannada","Action|Drama","India","Prashanth Neel","Yash;Sanjay Dutt","100 Cr","1200 Cr","Rocky battles government and new rival for gold empire",8.4),
("Kantara",2022,"Kannada","Action|Thriller","India","Rishab Shetty","Rishab Shetty","16 Cr","400 Cr","Forest officer clashes with villagers protecting ancient traditions",8.5),
("777 Charlie",2022,"Kannada","Drama|Adventure","India","Kiranraj K","Rakshit Shetty","30 Cr","83 Cr","Lonely factory worker transformed by adopting a stray dog",8.7),
("Kirik Party",2016,"Kannada","Comedy|Romance","India","Rishab Shetty","Rakshit Shetty","3 Cr","36 Cr","Engineering students wild college life and first love",7.7),
("Lucia",2013,"Kannada","Thriller|Drama","India","Pawan Kumar","Sathish Neenasam","35 Lakhs","5 Cr","Usher uses dream pills blurring reality and fantasy",8.3),
("Ulidavaru Kandanthe",2014,"Kannada","Crime|Thriller","India","Rakshit Shetty","Rakshit Shetty","3 Cr","16 Cr","Non-linear crime tale told from multiple perspectives",8.1),
# Hollywood
("The Shawshank Redemption",1994,"English","Drama|Crime","USA","Frank Darabont","Tim Robbins;Morgan Freeman","25M","58M","Wrongly imprisoned man finds hope and freedom over decades",9.3),
("The Godfather",1972,"English","Crime|Drama","USA","Francis Ford Coppola","Marlon Brando;Al Pacino","6M","287M","Aging patriarch transfers mafia empire to reluctant youngest son",9.2),
("The Dark Knight",2008,"English","Action|Crime","USA","Christopher Nolan","Christian Bale;Heath Ledger","185M","1B","Batman faces anarchist Joker threatening to destroy Gotham",9.0),
("Pulp Fiction",1994,"English","Crime|Drama","USA","Quentin Tarantino","John Travolta;Samuel L. Jackson","8M","214M","Interwoven tales of crime in Los Angeles underworld",8.9),
("Schindlers List",1993,"English","Biography|Drama","USA","Steven Spielberg","Liam Neeson;Ralph Fiennes","22M","322M","Businessman saves thousand Jews during the Holocaust",9.0),
("Fight Club",1999,"English","Drama|Thriller","USA","David Fincher","Brad Pitt;Edward Norton","63M","101M","Insomniac and soap salesman start an underground fight club",8.8),
("Forrest Gump",1994,"English","Drama|Romance","USA","Robert Zemeckis","Tom Hanks;Robin Wright","55M","678M","Simple man accidentally influences major historical events",8.8),
("Inception",2010,"English","Action|Sci-Fi","USA","Christopher Nolan","Leonardo DiCaprio;Tom Hardy","160M","836M","Thief enters dreams to plant an idea in targets mind",8.8),
("The Matrix",1999,"English","Action|Sci-Fi","USA","The Wachowskis","Keanu Reeves;Laurence Fishburne","63M","467M","Hacker discovers reality is a simulated computer program",8.7),
("Interstellar",2014,"English","Sci-Fi|Drama","USA","Christopher Nolan","Matthew McConaughey;Anne Hathaway","165M","677M","Astronauts travel through wormhole to find new habitable planet",8.7),
("The Lord of the Rings The Fellowship",2001,"English","Fantasy|Adventure","USA","Peter Jackson","Elijah Wood;Ian McKellen","93M","897M","Hobbit embarks on epic quest to destroy an evil ring",8.8),
("The Lord of the Rings Return of the King",2003,"English","Fantasy|Adventure","USA","Peter Jackson","Elijah Wood;Viggo Mortensen","94M","1.1B","Final battle for Middle-earth as ring nears destruction",9.0),
("Gladiator",2000,"English","Action|Drama","USA","Ridley Scott","Russell Crowe;Joaquin Phoenix","103M","460M","Roman general turned gladiator seeks revenge against corrupt emperor",8.5),
("Titanic",1997,"English","Romance|Drama","USA","James Cameron","Leonardo DiCaprio;Kate Winslet","200M","2.2B","Star-crossed lovers meet aboard the doomed luxury liner",7.9),
("Avatar",2009,"English","Action|Sci-Fi","USA","James Cameron","Sam Worthington;Zoe Saldana","237M","2.9B","Marine on alien planet joins natives against human exploitation",7.9),
("Jurassic Park",1993,"English","Adventure|Sci-Fi","USA","Steven Spielberg","Sam Neill;Laura Dern","63M","1B","Cloned dinosaurs escape containment in island theme park",8.2),
("The Shining",1980,"English","Horror|Thriller","USA","Stanley Kubrick","Jack Nicholson;Shelley Duvall","19M","44M","Isolated hotel caretaker descends into murderous madness",8.4),
("Back to the Future",1985,"English","Adventure|Comedy","USA","Robert Zemeckis","Michael J. Fox;Christopher Lloyd","19M","389M","Teen accidentally travels back in time in a DeLorean",8.5),
("The Terminator",1984,"English","Action|Sci-Fi","USA","James Cameron","Arnold Schwarzenegger;Linda Hamilton","6.4M","78M","Cyborg assassin sent from future to kill a waitress",8.1),
("Alien",1979,"English","Sci-Fi|Horror","USA","Ridley Scott","Sigourney Weaver","11M","203M","Space crew encounters deadly extraterrestrial organism aboard ship",8.5),
("Jaws",1975,"English","Thriller|Adventure","USA","Steven Spielberg","Roy Scheider;Robert Shaw","9M","470M","Sheriff hunts a massive great white shark terrorizing beaches",8.1),
("Raiders of the Lost Ark",1981,"English","Action|Adventure","USA","Steven Spielberg","Harrison Ford","20M","389M","Archaeologist races Nazis to find the biblical Ark",8.4),
("Star Wars A New Hope",1977,"English","Sci-Fi|Adventure","USA","George Lucas","Mark Hamill;Harrison Ford","11M","775M","Farm boy joins rebels to destroy planet-killing space station",8.6),
("The Empire Strikes Back",1980,"English","Sci-Fi|Adventure","USA","Irvin Kershner","Mark Hamill;Harrison Ford","18M","538M","Rebel alliance faces devastating Imperial counterattack",8.7),
("Rocky",1976,"English","Drama|Sports","USA","John G. Avildsen","Sylvester Stallone","1M","225M","Unknown boxer gets shot at world heavyweight championship",8.1),
("Saving Private Ryan",1998,"English","War|Drama","USA","Steven Spielberg","Tom Hanks;Matt Damon","70M","482M","Squad searches for a paratrooper during D-Day invasion",8.6),
("The Silence of the Lambs",1991,"English","Thriller|Crime","USA","Jonathan Demme","Jodie Foster;Anthony Hopkins","19M","273M","FBI trainee seeks imprisoned cannibals help to catch killer",8.6),
("Se7en",1995,"English","Crime|Thriller","USA","David Fincher","Brad Pitt;Morgan Freeman","33M","327M","Detectives hunt serial killer using seven deadly sins",8.6),
("Good Will Hunting",1997,"English","Drama","USA","Gus Van Sant","Matt Damon;Robin Williams","10M","226M","Genius janitor gets therapy to unlock his potential",8.3),
("The Departed",2006,"English","Crime|Thriller","USA","Martin Scorsese","Leonardo DiCaprio;Matt Damon;Jack Nicholson","90M","291M","Mole in police and mole in mob race to identify each other",8.5),
("Django Unchained",2012,"English","Western|Drama","USA","Quentin Tarantino","Jamie Foxx;Christoph Waltz","100M","425M","Freed slave teams with bounty hunter to rescue his wife",8.5),
("The Wolf of Wall Street",2013,"English","Biography|Crime","USA","Martin Scorsese","Leonardo DiCaprio;Jonah Hill","100M","392M","Stockbroker rises to wealth through fraud and corruption",8.2),
("Mad Max Fury Road",2015,"English","Action|Sci-Fi","USA","George Miller","Tom Hardy;Charlize Theron","150M","380M","Warrior and rebel flee across wasteland from tyrant warlord",8.1),
("Whiplash",2014,"English","Drama|Music","USA","Damien Chazelle","Miles Teller;J.K. Simmons","3.3M","49M","Jazz drummer pushed to limits by ruthless instructor",8.5),
("La La Land",2016,"English","Romance|Music","USA","Damien Chazelle","Ryan Gosling;Emma Stone","30M","446M","Jazz pianist and actress chase dreams in Los Angeles",8.0),
("The Social Network",2010,"English","Biography|Drama","USA","David Fincher","Jesse Eisenberg;Andrew Garfield","40M","225M","Harvard student creates Facebook amid lawsuits and betrayal",7.8),
("A Beautiful Mind",2001,"English","Biography|Drama","USA","Ron Howard","Russell Crowe;Jennifer Connelly","58M","316M","Mathematical genius battles schizophrenia while making breakthroughs",8.2),
("Braveheart",1995,"English","Action|Biography","USA","Mel Gibson","Mel Gibson;Sophie Marceau","72M","210M","Scottish warrior leads revolt against English tyranny",8.4),
("The Green Mile",1999,"English","Drama|Fantasy","USA","Frank Darabont","Tom Hanks;Michael Clarke Duncan","60M","286M","Death row guard discovers an inmates miraculous healing power",8.6),
("Cast Away",2000,"English","Drama|Adventure","USA","Robert Zemeckis","Tom Hanks","90M","430M","FedEx executive survives alone on deserted island for years",7.8),
("No Country for Old Men",2007,"English","Crime|Thriller","USA","Coen Brothers","Javier Bardem;Josh Brolin","25M","171M","Hunter finds drug money pursued by unstoppable hitman",8.2),
("Parasite",2019,"English","Thriller|Drama","South Korea","Bong Joon-ho","Song Kang-ho;Choi Woo-shik","11M","266M","Poor family infiltrates wealthy household with devastating consequences",8.5),
("Get Out",2017,"English","Horror|Thriller","USA","Jordan Peele","Daniel Kaluuya;Allison Williams","4.5M","255M","Black man uncovers disturbing secret at girlfriends white family estate",7.7),
("Everything Everywhere All at Once",2022,"English","Action|Comedy","USA","Daniels","Michelle Yeoh;Ke Huy Quan","25M","141M","Laundromat owner jumps through multiverses to save reality",7.8),
("Oppenheimer",2023,"English","Biography|Drama","USA","Christopher Nolan","Cillian Murphy;Robert Downey Jr.","100M","952M","Physicist leads Manhattan Project haunted by atomic bomb consequences",8.3),
("Top Gun Maverick",2022,"English","Action|Drama","USA","Joseph Kosinski","Tom Cruise;Miles Teller","170M","1.5B","Veteran pilot trains Top Gun graduates for impossible mission",8.2),
("John Wick",2014,"English","Action|Thriller","USA","Chad Stahelski","Keanu Reeves","20M","86M","Retired assassin goes on rampage after gangsters kill his dog",7.4),
("Joker",2019,"English","Crime|Drama","USA","Todd Phillips","Joaquin Phoenix;Robert De Niro","55M","1.07B","Failed comedian descends into madness becoming iconic villain",8.4),
("The Batman",2022,"English","Action|Crime","USA","Matt Reeves","Robert Pattinson;Zoe Kravitz","185M","772M","Young Batman investigates corruption with the Riddlers clues",7.8),
("Avengers Endgame",2019,"English","Action|Adventure","USA","Russo Brothers","Robert Downey Jr.;Chris Evans","356M","2.8B","Superheroes attempt to reverse universal destruction in time heist",8.4),
("Iron Man",2008,"English","Action|Sci-Fi","USA","Jon Favreau","Robert Downey Jr.;Gwyneth Paltrow","140M","585M","Billionaire builds powered suit to fight weapons dealers",7.9),
("Black Panther",2018,"English","Action|Adventure","USA","Ryan Coogler","Chadwick Boseman;Michael B. Jordan","200M","1.3B","King of hidden African nation defends throne from challenger",7.3),
("Spider-Man No Way Home",2021,"English","Action|Adventure","USA","Jon Watts","Tom Holland;Zendaya","200M","1.9B","Multiverse tears open bringing villains from other dimensions",8.2),
("Guardians of the Galaxy",2014,"English","Action|Comedy","USA","James Gunn","Chris Pratt;Zoe Saldana","170M","773M","Ragtag space outlaws unite to save the galaxy from destruction",8.0),
("The Avengers",2012,"English","Action|Adventure","USA","Joss Whedon","Robert Downey Jr.;Chris Evans","220M","1.5B","Earths mightiest heroes unite against alien invasion",8.0),
("Wonder Woman",2017,"English","Action|Fantasy","USA","Patty Jenkins","Gal Gadot;Chris Pine","149M","823M","Amazon warrior princess enters World War I to stop Ares",7.4),
("Frozen",2013,"English","Animation|Fantasy","USA","Chris Buck;Jennifer Lee","Kristen Bell;Idina Menzel","150M","1.3B","Princess sets out to find sister whose powers froze the kingdom",7.4),
("Toy Story",1995,"English","Animation|Comedy","USA","John Lasseter","Tom Hanks;Tim Allen","30M","373M","Toys come alive and compete for owners affection",8.3),
("Finding Nemo",2003,"English","Animation|Adventure","USA","Andrew Stanton","Albert Brooks;Ellen DeGeneres","94M","940M","Clownfish crosses ocean to find his captured son",8.2),
("The Lion King",1994,"English","Animation|Adventure","USA","Roger Allers;Rob Minkoff","Matthew Broderick;James Earl Jones","45M","969M","Lion cub reclaims his kingdom from treacherous uncle",8.5),
("Up",2009,"English","Animation|Adventure","USA","Pete Docter","Ed Asner;Jordan Nagai","175M","735M","Elderly man flies house with balloons to fulfill dream",8.3),
("Inside Out",2015,"English","Animation|Comedy","USA","Pete Docter","Amy Poehler;Phyllis Smith","175M","857M","Emotions inside a girls mind navigate her move to new city",8.1),
("Coco",2017,"English","Animation|Fantasy","USA","Lee Unkrich","Anthony Gonzalez","175M","807M","Boy enters Land of the Dead to find his musician ancestor",8.4),
("WALL-E",2008,"English","Animation|Sci-Fi","USA","Andrew Stanton","Ben Burtt","180M","521M","Lonely robot on abandoned Earth finds love and humanitys future",8.4),
("Dunkirk",2017,"English","War|Action","USA","Christopher Nolan","Fionn Whitehead;Tom Hardy","100M","526M","Allied soldiers evacuated from beaches under enemy fire",7.8),
("Tenet",2020,"English","Action|Sci-Fi","USA","Christopher Nolan","John David Washington;Robert Pattinson","200M","365M","Agent uses time inversion to prevent World War III",7.3),
("The Hunger Games",2012,"English","Action|Sci-Fi","USA","Gary Ross","Jennifer Lawrence;Josh Hutcherson","78M","694M","Teen fights for survival in televised death competition",7.2),
("Gone Girl",2014,"English","Thriller|Mystery","USA","David Fincher","Ben Affleck;Rosamund Pike","61M","369M","Wifes disappearance reveals dark secrets in a marriage",8.1),
("The Pianist",2002,"English","Biography|War","USA","Roman Polanski","Adrien Brody","35M","120M","Jewish pianist survives Warsaw ghetto during Nazi occupation",8.5),
("Barbie",2023,"English","Comedy|Fantasy","USA","Greta Gerwig","Margot Robbie;Ryan Gosling","145M","1.4B","Doll ventures into real world and discovers self-identity",6.8),
("Dune",2021,"English","Sci-Fi|Adventure","USA","Denis Villeneuve","Timothee Chalamet;Zendaya","165M","402M","Young heir travels to dangerous desert planet for spice control",8.0),
("Dune Part Two",2024,"English","Sci-Fi|Adventure","USA","Denis Villeneuve","Timothee Chalamet;Zendaya","190M","711M","Messiah leads desert warriors against galactic oppressors",8.5),
("The Prestige",2006,"English","Drama|Mystery","USA","Christopher Nolan","Christian Bale;Hugh Jackman","40M","109M","Rival magicians obsessive feud leads to dangerous consequences",8.5),
("Inglourious Basterds",2009,"English","War|Drama","USA","Quentin Tarantino","Brad Pitt;Christoph Waltz","70M","321M","Jewish soldiers plot to assassinate Nazi leaders in occupied France",8.4),
("Shutter Island",2010,"English","Thriller|Mystery","USA","Martin Scorsese","Leonardo DiCaprio;Mark Ruffalo","80M","295M","U.S. Marshal investigates asylum disappearance uncovering dark truth",8.2),
("The Truman Show",1998,"English","Drama|Comedy","USA","Peter Weir","Jim Carrey;Ed Harris","60M","264M","Man discovers his entire life is a television show",8.2),
("Eternal Sunshine of the Spotless Mind",2004,"English","Romance|Sci-Fi","USA","Michel Gondry","Jim Carrey;Kate Winslet","20M","72M","Couple erases memories of each other after painful breakup",8.3),
("Blade Runner 2049",2017,"English","Sci-Fi|Thriller","USA","Denis Villeneuve","Ryan Gosling;Harrison Ford","150M","259M","Replicant cop uncovers secret threatening humanitys future",8.0),
("There Will Be Blood",2007,"English","Drama","USA","Paul Thomas Anderson","Daniel Day-Lewis","25M","76M","Ruthless oilman builds empire destroying everything in his path",8.2),
("Knives Out",2019,"English","Mystery|Comedy","USA","Rian Johnson","Daniel Craig;Chris Evans","40M","311M","Detective investigates wealthy familys patriarchs suspicious death",7.9),
("The Grand Budapest Hotel",2014,"English","Comedy|Drama","USA","Wes Anderson","Ralph Fiennes;Tony Revolori","25M","173M","Legendary concierge framed for murder flees with lobby boy",8.1),
("Gravity",2013,"English","Sci-Fi|Thriller","USA","Alfonso Cuaron","Sandra Bullock;George Clooney","100M","723M","Astronaut fights for survival after space station destruction",7.7),
("Bohemian Rhapsody",2018,"English","Biography|Music","USA","Bryan Singer","Rami Malek","52M","903M","Freddie Mercurys journey as lead singer of Queen",7.9),
("A Quiet Place",2018,"English","Horror|Thriller","USA","John Krasinski","John Krasinski;Emily Blunt","17M","340M","Family survives monsters that hunt by sound in silence",7.5),
("The Revenant",2015,"English","Adventure|Drama","USA","Alejandro Gonzalez Inarritu","Leonardo DiCaprio;Tom Hardy","135M","533M","Frontiersman survives bear attack and betrayal seeking revenge",8.0),
("1917",2019,"English","War|Drama","USA","Sam Mendes","George MacKay;Dean-Charles Chapman","95M","384M","Two soldiers race across enemy territory to deliver critical message",8.2),
# === MORE MOVIES - FILLING GENRE GAPS ===
# Horror
("The Exorcist",1973,"English","Horror|Thriller","USA","William Friedkin","Linda Blair;Max von Sydow","12M","441M","Mother seeks help when daughter is possessed by a demon",8.1),
("Hereditary",2018,"English","Horror|Drama","USA","Ari Aster","Toni Collette;Alex Wolff","10M","79M","Family unravels terrifying secrets after grandmothers death",7.3),
("The Conjuring",2013,"English","Horror|Thriller","USA","James Wan","Vera Farmiga;Patrick Wilson","20M","319M","Paranormal investigators help a family in a haunted farmhouse",7.5),
("Us",2019,"English","Horror|Thriller","USA","Jordan Peele","Lupita Nyongo;Winston Duke","20M","255M","Family confronted by sinister doppelgangers on vacation",6.8),
("It",2017,"English","Horror|Fantasy","USA","Andy Muschietti","Bill Skarsgard;Jaeden Martell","35M","700M","Children face a shapeshifting clown terrorizing their town",7.3),
("Midsommar",2019,"English","Horror|Drama","USA","Ari Aster","Florence Pugh;Jack Reynor","9M","48M","Couple attends Swedish midsummer festival hiding dark rituals",7.1),
("Tumbbad",2018,"Hindi","Horror|Fantasy","India","Rahi Anil Barve","Sohum Shah","5 Cr","13 Cr","Man obsessively pursues a mythological treasure across generations",8.3),
("Pee Mak",2013,"Thai","Horror|Comedy","Thailand","Banjong Pisanthanakun","Mario Maurer","3M","33M","Soldier returns from war to a wife who may be a ghost",7.2),
# Mystery
("Zodiac",2007,"English","Mystery|Crime","USA","David Fincher","Jake Gyllenhaal;Robert Downey Jr.","65M","84M","Cartoonist becomes obsessed with tracking the Zodiac killer",7.7),
("Prisoners",2013,"English","Mystery|Thriller","USA","Denis Villeneuve","Hugh Jackman;Jake Gyllenhaal","46M","122M","Father takes matters into own hands when daughters go missing",8.1),
("Mystic River",2003,"English","Mystery|Drama","USA","Clint Eastwood","Sean Penn;Tim Robbins;Kevin Bacon","25M","156M","Three childhood friends reunited by a murder investigation",7.9),
("Talaash",2012,"Hindi","Mystery|Thriller","India","Reema Kagti","Aamir Khan;Kareena Kapoor;Rani Mukerji","35 Cr","89 Cr","Inspector investigates a celebrity death with a supernatural twist",7.2),
("Drishyam 2",2021,"Malayalam","Mystery|Thriller","India","Jeethu Joseph","Mohanlal","20 Cr","155 Cr","Family man faces renewed investigation six years after crime",8.4),
# Music
("Aashiqui 2",2013,"Hindi","Romance|Music","India","Mohit Suri","Aditya Roy Kapur;Shraddha Kapoor","16 Cr","109 Cr","Fading singer helps a young talent rise while he self-destructs",7.4),
("Rocketry The Nambi Effect",2022,"Hindi","Biography|Music","India","R. Madhavan","R. Madhavan","50 Cr","40 Cr","Untold story of ISRO scientist wrongly accused of espionage",8.8),
("Chamkila",2024,"Hindi","Biography|Music","India","Imtiaz Ali","Diljit Dosanjh;Parineeti Chopra","70 Cr","OTT","Rise and tragic end of Punjabs biggest pop star",7.8),
("A Star Is Born",2018,"English","Romance|Music","USA","Bradley Cooper","Bradley Cooper;Lady Gaga","36M","436M","Musician discovers and falls in love with a struggling artist",7.6),
("Amadeus",1984,"English","Biography|Music","USA","Milos Forman","F. Murray Abraham;Tom Hulce","18M","91M","Jealous composer plots against the genius Wolfgang Mozart",8.4),
("8 Mile",2002,"English","Drama|Music","USA","Curtis Hanson","Eminem;Kim Basinger","41M","242M","Detroit rapper battles through poverty to prove himself",7.1),
("Udaan",2010,"Hindi","Drama|Music","India","Vikramaditya Motwane","Rajat Barmecha","4 Cr","4.7 Cr","Teen escapes abusive father to pursue his passion for writing",8.1),
# Sports
("Lagaan",2001,"Hindi","Drama|Sports","India","Ashutosh Gowariker","Aamir Khan","25 Cr","65 Cr","Villagers challenge British rulers to a cricket match to avoid tax",8.1),
("Mary Kom",2014,"Hindi","Biography|Sports","India","Omung Kumar","Priyanka Chopra","30 Cr","62 Cr","Biopic of Indian boxing champion Mary Kom from Manipur",6.8),
("Sultan",2016,"Hindi","Sports|Drama","India","Ali Abbas Zafar","Salman Khan;Anushka Sharma","75 Cr","300 Cr","Retired wrestler returns to the ring for his estranged wife",6.2),
("Toofaan",2021,"Hindi","Sports|Drama","India","Rakeysh Omprakash Mehra","Farhan Akhtar","50 Cr","OTT","Street thug transforms into a national-level boxer",6.7),
("Creed",2015,"English","Drama|Sports","USA","Ryan Coogler","Michael B. Jordan;Sylvester Stallone","35M","173M","Apollos son trains under Rocky to make his own legacy",7.6),
("Raging Bull",1980,"English","Biography|Sports","USA","Martin Scorsese","Robert De Niro;Joe Pesci","18M","23M","Self-destructive boxer rises and falls inside and outside ring",8.2),
("Moneyball",2011,"English","Biography|Sports","USA","Bennett Miller","Brad Pitt;Jonah Hill","50M","110M","Manager uses analytics to build a winning baseball team",7.6),
("Chariots of Fire",1981,"English","Biography|Sports","UK","Hugh Hudson","Ben Cross;Ian Charleson","5.5M","59M","Two British athletes compete in 1924 Olympics with different motives",7.2),
# Western
("The Good the Bad and the Ugly",1966,"English","Western|Adventure","Italy","Sergio Leone","Clint Eastwood;Lee Van Cleef","1.2M","25M","Three gunmen compete for Confederate gold during Civil War",8.8),
("Unforgiven",1992,"English","Western|Drama","USA","Clint Eastwood","Clint Eastwood;Gene Hackman;Morgan Freeman","14M","159M","Retired outlaw takes one last job to help a friend",8.2),
("True Grit",2010,"English","Western|Adventure","USA","Coen Brothers","Jeff Bridges;Hailee Steinfeld;Matt Damon","38M","252M","Young girl hires a tough marshal to track her fathers killer",7.6),
("The Hateful Eight",2015,"English","Western|Mystery","USA","Quentin Tarantino","Samuel L. Jackson;Kurt Russell","44M","155M","Bounty hunters trapped in blizzard discover deadly betrayal",7.8),
("Tombstone",1993,"English","Western|Action","USA","George P. Cosmatos","Kurt Russell;Val Kilmer","25M","56M","Wyatt Earp and Doc Holliday clash with outlaw Cowboys",7.8),
# Family
("My Name Is Khan",2010,"Hindi","Drama|Family","India","Karan Johar","Shah Rukh Khan;Kajol","40 Cr","80 Cr","Autistic Muslim man journeys across America to meet the president",8.0),
("Paa",2009,"Hindi","Drama|Family","India","R. Balki","Amitabh Bachchan;Abhishek Bachchan;Vidya Balan","26 Cr","55 Cr","Boy with progeria teaches his parents the meaning of life",7.3),
("Hum Aapke Hain Koun",1994,"Hindi","Romance|Family","India","Sooraj Barjatya","Salman Khan;Madhuri Dixit","3 Cr","135 Cr","Two families bond through celebrations and unexpected tragedy",7.3),
("The Pursuit of Happyness",2006,"English","Biography|Family","USA","Gabriele Muccino","Will Smith;Jaden Smith","55M","307M","Homeless father and son struggle toward a better life",8.0),
("Home Alone",1990,"English","Comedy|Family","USA","Chris Columbus","Macaulay Culkin;Joe Pesci","18M","476M","Kid left behind defends home from bumbling burglars at Christmas",7.7),
("E.T. the Extra-Terrestrial",1982,"English","Sci-Fi|Family","USA","Steven Spielberg","Henry Thomas;Drew Barrymore","10.5M","793M","Boy befriends a stranded alien and helps it phone home",7.9),
("Spirited Away",2001,"Japanese","Animation|Family","Japan","Hayao Miyazaki","Rumi Hiiragi;Miyu Irino","19M","395M","Girl enters spirit world to save her transformed parents",8.6),
("Wonder",2017,"English","Drama|Family","USA","Stephen Chbosky","Jacob Tremblay;Julia Roberts","20M","305M","Boy with facial differences navigates public school for first time",8.0),
# History
("Lincoln",2012,"English","Biography|History","USA","Steven Spielberg","Daniel Day-Lewis;Sally Field","65M","275M","President fights to pass 13th Amendment and end slavery",7.3),
("Jodhaa Akbar",2008,"Hindi","Romance|History","India","Ashutosh Gowariker","Hrithik Roshan;Aishwarya Rai","40 Cr","52 Cr","Mughal emperor falls in love with a Rajput princess",7.5),
("Bajirao Mastani",2015,"Hindi","Drama|History","India","Sanjay Leela Bhansali","Ranveer Singh;Deepika Padukone;Priyanka Chopra","145 Cr","187 Cr","Maratha warrior falls for a Muslim warrior princess",7.2),
("Panipat",2019,"Hindi","Action|History","India","Ashutosh Gowariker","Arjun Kapoor;Kriti Sanon","92 Cr","35 Cr","Third Battle of Panipat between Marathas and Afghan invaders",5.6),
("Gandhi",1982,"English","Biography|History","UK","Richard Attenborough","Ben Kingsley","22M","128M","Life of Mahatma Gandhi from South Africa to Indian independence",8.0),
("Dunkirk",2017,"English","War|History","USA","Christopher Nolan","Fionn Whitehead;Tom Hardy","100M","526M","Allied soldiers desperate evacuation from French beaches",7.8),
("The Imitation Game",2014,"English","Biography|History","UK","Morten Tyldum","Benedict Cumberbatch;Keira Knightley","14M","233M","Alan Turing cracks Nazi Enigma code during World War II",8.0),
("12 Years a Slave",2013,"English","Biography|History","USA","Steve McQueen","Chiwetel Ejiofor;Lupita Nyongo","20M","187M","Free man kidnapped and sold into slavery fights for freedom",8.1),
# Legal/Political
("Jolly LLB 2",2017,"Hindi","Comedy|Legal","India","Subhash Kapoor","Akshay Kumar","50 Cr","117 Cr","Small-time lawyer takes on a powerful encounter case",7.2),
("Section 375",2019,"Hindi","Drama|Legal","India","Ajay Bahl","Akshaye Khanna;Richa Chadha","7 Cr","13 Cr","Legal drama exploring consent and truth in a rape case",7.5),
("A Few Good Men",1992,"English","Drama|Legal","USA","Rob Reiner","Tom Cruise;Jack Nicholson;Demi Moore","40M","243M","Military lawyer uncovers a deadly cover-up at Guantanamo Bay",7.7),
("To Kill a Mockingbird",1962,"English","Drama|Legal","USA","Robert Mulligan","Gregory Peck","2M","13M","Lawyer defends a black man accused of rape in the racist South",8.3),
("The Lincoln Lawyer",2011,"English","Crime|Legal","USA","Brad Furman","Matthew McConaughey;Ryan Phillippe","40M","85M","Defense attorney discovers his client may be a serial killer",7.3),
("Nayak",2001,"Hindi","Drama|Political","India","S. Shankar","Anil Kapoor","20 Cr","25 Cr","TV journalist becomes Chief Minister for a day and fights corruption",7.5),
("Raajneeti",2010,"Hindi","Thriller|Political","India","Prakash Jha","Ranbir Kapoor;Ajay Devgn;Katrina Kaif","40 Cr","86 Cr","Mahabharata-inspired political power struggle within a family",6.6),
# Animation (additional)
("Shrek",2001,"English","Animation|Comedy","USA","Andrew Adamson;Vicky Jenson","Mike Myers;Eddie Murphy","60M","484M","Ogre rescues a princess to reclaim his swamp from fairy tale creatures",7.9),
("Ratatouille",2007,"English","Animation|Comedy","USA","Brad Bird","Patton Oswalt;Ian Holm","150M","623M","Rat with culinary dreams teams with a clumsy chef in Paris",8.1),
("Zootopia",2016,"English","Animation|Comedy","USA","Byron Howard;Rich Moore","Ginnifer Goodwin;Jason Bateman","150M","1B","Bunny cop and fox con artist uncover a city-wide conspiracy",8.0),
("Spider-Man Into the Spider-Verse",2018,"English","Animation|Action","USA","Bob Persichetti","Shameik Moore;Jake Johnson","90M","375M","Teen becomes Spider-Man and meets alternate universe counterparts",8.4),
("Kung Fu Panda",2008,"English","Animation|Action","USA","Mark Osborne;John Stevenson","Jack Black;Dustin Hoffman","130M","631M","Clumsy panda chosen as the legendary Dragon Warrior",7.6),
("Moana",2016,"English","Animation|Adventure","USA","Ron Clements;John Musker","Aulii Cravalho;Dwayne Johnson","150M","643M","Polynesian girl sails to save her island with a demigod",7.6),
("Howls Moving Castle",2004,"Japanese","Animation|Fantasy","Japan","Hayao Miyazaki","Chieko Baisho","24M","235M","Cursed girl finds refuge in a wizards magical moving castle",8.2),
("My Neighbor Totoro",1988,"Japanese","Animation|Family","Japan","Hayao Miyazaki","Noriko Hidaka","3.7M","40M","Two sisters befriend magical forest spirits in rural Japan",8.2),
# War (additional)
("Hacksaw Ridge",2016,"English","Biography|War","USA","Mel Gibson","Andrew Garfield","40M","175M","Conscientious objector saves 75 lives in WWII without a weapon",8.1),
("Apocalypse Now",1979,"English","Drama|War","USA","Francis Ford Coppola","Martin Sheen;Marlon Brando","31M","150M","Captain sent to assassinate a rogue colonel in Vietnam jungle",8.4),
("Full Metal Jacket",1987,"English","Drama|War","USA","Stanley Kubrick","Matthew Modine;R. Lee Ermey","30M","120M","Marines journey from boot camp to the horrors of Vietnam war",8.3),
("Black Hawk Down",2001,"English","Action|War","USA","Ridley Scott","Josh Hartnett;Ewan McGregor","92M","172M","US soldiers fight for survival during Battle of Mogadishu",7.7),
("Border",1997,"Hindi","Drama|War","India","J.P. Dutta","Sunny Deol;Sunil Shetty;Akshaye Khanna","10 Cr","30 Cr","Indian soldiers defend the Longewala post during 1971 war",7.8),
("LOC Kargil",2003,"Hindi","Action|War","India","J.P. Dutta","Sanjay Dutt;Ajay Devgn","25 Cr","12 Cr","Indian Army battles Pakistani forces during Kargil War",5.9),
("Lakshya",2004,"Hindi","Drama|War","India","Farhan Akhtar","Hrithik Roshan;Preity Zinta","28 Cr","22 Cr","Aimless young man finds purpose during Kargil conflict",7.8),
("Uri The Surgical Strike",2019,"Hindi","Action|War","India","Aditya Dhar","Vicky Kaushal","35 Cr","342 Cr","Indian Army executes surgical strikes across the border",8.2),
]

def main():
    print("="*60)
    print("Building Movie Dataset with", len(MOVIES), "films")
    print("="*60)
    
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Build movies DataFrame
    cols = ["title","year","language","genres","country","director","actors","budget","collection","plot","rating"]
    rows = []
    for i, m in enumerate(MOVIES, 1):
        rows.append({"id": i, **dict(zip(cols, m))})
    
    movies_df = pd.DataFrame(rows)
    movies_df.to_csv("data/movies.csv", index=False)
    print(f"Saved {len(movies_df)} movies to data/movies.csv")
    
    # Generate ratings (120k ratings from 1000 users)
    np.random.seed(42)
    ratings = []
    for _ in range(120000):
        uid = np.random.randint(1, 1001)
        mid = np.random.choice(movies_df["id"].values)
        base = movies_df[movies_df["id"]==mid]["rating"].values[0]
        r = np.clip(np.random.normal(base, 1.2), 1.0, 10.0)
        ts = int(datetime.now().timestamp()) - np.random.randint(0, 63072000)
        ratings.append({"user_id":uid,"movie_id":mid,"rating":round(r,1),"timestamp":ts})
    
    ratings_df = pd.DataFrame(ratings)
    ratings_df.to_csv("data/ratings.csv", index=False)
    print(f"Saved {len(ratings_df)} ratings from {ratings_df['user_id'].nunique()} users")
    
    # Generate metadata JSON
    metadata = []
    for _, row in movies_df.iterrows():
        actors = row["actors"].split(";") if isinstance(row["actors"], str) else [row["actors"]]
        metadata.append({
            "movie_id": int(row["id"]),
            "title": row["title"],
            "year": int(row["year"]),
            "language": row["language"],
            "country": row["country"],
            "genres": row["genres"],
            "director": row["director"],
            "actors": actors,
            "plot": f"{row['title']} - {row['plot']}",
            "budget": row["budget"],
            "collection": row["collection"],
            "imdb_rating": float(row["rating"]),
            "release_year": int(row["year"]),
            "primary_genre": row["genres"].split("|")[0]
        })
    
    with open("models/movie_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Saved metadata for {len(metadata)} movies")
    
    # Stats
    print("\n" + "="*60)
    for lang, cnt in movies_df["language"].value_counts().items():
        print(f"  {lang}: {cnt} movies")
    print(f"\nTotal: {len(movies_df)} movies, {len(ratings_df)} ratings")
    print("="*60)

if __name__ == "__main__":
    main()
